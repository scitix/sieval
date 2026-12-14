"""Output budget: up to a task's ceiling, as much as the served window leaves.

A task that declares an :class:`OutputBudget` asks each request for up to its
``max_tokens`` (the ceiling), but never more than the window the model is
served at leaves after the prompt and the task's ``reserve``::

    budget = min(ceiling, window - prompt_tokens - reserve)

The window is the serving plan's, never the task's: a task that assumed a
larger one is refused before the run (``sieval.cli.serving``).

* :func:`size_budget` is the arithmetic.
* :func:`count_prompt_tokens` asks the engine serving the model how many tokens
  a prepared request's prompt is, through its ``/tokenize`` route. Only an
  engine that renders the prompt the way it serves it can answer
  (:data:`COUNTING_ENGINES`); anything else is unknown, and nothing is sized.
* A request the window cut below its ceiling records it on its output
  (``ModelOutput.budget``), so the runner counts it and an anomaly rule flags
  the rollouts it truncated.
* A refusal of a request whose prompt fit is :class:`BudgetOverflowError`, a
  failed sample rather than a blank answer: it says nothing about the model.
  Decided by the counts when known, else by the server's wording
  (:func:`is_budget_overflow_text`).

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import httpx
import openai
from loguru import logger

from sieval.core.types import JSONValue

#: Failure reason of a sample whose request the server refused although its
#: prompt fit: the budget pushed it over. Persisted, so the spelling is frozen.
BUDGET_OVERFLOW = "budget_overflow"

#: Name of the per-task count of samples the window cut below their ceiling,
#: in ``report.json``'s ``sieval`` block.
BUDGET_CLAMPED = "budget_clamped"

#: Engines whose ``/tokenize`` renders a request's prompt as it is served:
#: SGLang (0.5.17 and later take chat messages) and vLLM.
COUNTING_ENGINES = frozenset({"sglang", "vllm"})

#: Statuses of an engine without a ``/tokenize`` route.
_NO_ROUTE = frozenset({404, 405})

#: Keys of a Chat Completions body that change how its prompt is rendered.
_CHAT_PROMPT_KEYS = ("messages", "tools", "tool_choice", "reasoning_effort")

#: Lowercase fragments of a refusal that names the requested completion, so the
#: prompt fit and the budget pushed it over. SGLang: "You requested a total of
#: T tokens: P tokens from the input messages and C tokens for the completion."
#: vLLM: "you requested T tokens (P in the messages, C in the completion)",
#: and "'max_tokens' or 'max_completion_tokens' is too large".
_BUDGET_MARKERS = (
    "requested token count exceeds",
    "tokens for the completion",
    "in the completion)",
    "'max_tokens' or 'max_completion_tokens' is too large",
    "max_tokens is too large",
)


class TokenizeUnsupported(Exception):
    """The engine has no ``/tokenize`` route; stop asking it."""


class BudgetOverflowError(Exception):
    """The server refused a request whose prompt fit: its budget did not.

    The plan's fault, not the model's, so the sample fails as
    :data:`BUDGET_OVERFLOW` instead of being scored as a blank answer. A resume
    retries it.
    """


@dataclass(frozen=True)
class OutputBudget:
    """What a task asks for: up to *max_tokens*, keeping *reserve* tokens free.

    *window* is a context window the task sizes against itself, if it states
    one; SiEval refuses a plan that serves a smaller one, since every request
    sized against it may be refused.
    """

    max_tokens: int
    reserve: int = 0
    window: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.max_tokens, "OutputBudget.max_tokens", minimum=1)
        _check_int(self.reserve, "OutputBudget.reserve", minimum=0)
        if self.window is not None:
            _check_int(self.window, "OutputBudget.window", minimum=1)

    def to_json(self) -> dict[str, JSONValue]:
        """The budget as identities record it; ``window`` only when stated."""
        value: dict[str, JSONValue] = {
            "max_tokens": self.max_tokens,
            "reserve": self.reserve,
        }
        if self.window is not None:
            value["window"] = self.window
        return value

    def largest(self, window: int) -> int:
        """The most any request can be sent at *window*: a prompt is one token."""
        return max(0, min(self.max_tokens, window - 1 - self.reserve))


@dataclass(frozen=True)
class TokenBudgetPolicy:
    """Per candidate bounds. The total includes the engine-rendered input."""

    max_new_tokens: int | None = None
    max_total_tokens: int | None = None
    reserve: int = 0
    window: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens is None and self.max_total_tokens is None:
            raise ValueError("token_budget requires max_new_tokens or max_total_tokens")
        for key in ("max_new_tokens", "max_total_tokens", "window"):
            value = getattr(self, key)
            if value is not None:
                _check_int(value, "token_budget." + key, minimum=1)
        _check_int(self.reserve, "token_budget.reserve", minimum=0)

    @property
    def max_tokens(self) -> int:
        """Finite ceiling for planning, before the request is rendered."""
        if self.max_new_tokens is not None:
            return self.max_new_tokens
        assert self.max_total_tokens is not None
        return self.max_total_tokens

    def to_json(self) -> dict[str, JSONValue]:
        # Preserve the old digest for equivalent plugin declarations.
        record = OutputBudget(self.max_tokens, self.reserve, self.window).to_json()
        if self.max_total_tokens is not None:
            record["max_total_tokens"] = self.max_total_tokens
            if self.max_new_tokens is None:
                del record["max_tokens"]
        return record

    def sizing(self, window: int) -> "WindowSizing":
        return WindowSizing(
            window, self.reserve, self.max_total_tokens, self.max_tokens
        )

    def largest(self, window: int) -> int:
        return max(0, size_budget(self.max_tokens, 1, self.sizing(window)))


@dataclass(frozen=True)
class WindowSizing:
    """How the runner sizes the model under test's requests: its served window
    and the task's reserve."""

    window: int
    reserve: int = 0
    max_total_tokens: int | None = None
    ceiling: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.window, "WindowSizing.window", minimum=1)
        _check_int(self.reserve, "WindowSizing.reserve", minimum=0)


def _check_int(value: object, where: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}, got {value!r}")


def size_budget(
    ceiling: int,
    prompt_tokens: int,
    sizing: WindowSizing,
    *,
    reasoning_budget: int | None = None,
) -> int:
    """Intersect the generated, total and served limits once per candidate."""
    sent = min(ceiling, sizing.window - prompt_tokens - sizing.reserve)
    if sizing.max_total_tokens is not None:
        sent = min(sent, sizing.max_total_tokens - prompt_tokens)
    if reasoning_budget is not None and sent <= reasoning_budget:
        raise ValueError(
            f"reasoning.budget_tokens {reasoning_budget} "
            f"requires more than {sent} available generation tokens"
        )
    return sent


def budget_record(
    *, ceiling: int, sent: int, prompt_tokens: int, sizing: WindowSizing
) -> dict[str, JSONValue]:
    """What a sized output records as ``ModelOutput.budget``."""
    return {
        "max_tokens": ceiling,
        **(
            {"max_total_tokens": sizing.max_total_tokens}
            if sizing.max_total_tokens is not None
            else {}
        ),
        "sent": sent,
        "prompt_tokens": prompt_tokens,
        "window": sizing.window,
        "reserve": sizing.reserve,
    }


def is_clamped(record: object) -> bool:
    """Whether a :func:`budget_record` says the window cut the ceiling."""
    if not isinstance(record, Mapping):
        return False
    fields = cast(Mapping[str, object], record)
    sent = fields.get("sent")
    ceiling = fields.get("max_tokens")
    return isinstance(sent, int) and isinstance(ceiling, int) and sent < ceiling


def is_budget_overflow_text(text: str) -> bool:
    """Whether a context-length refusal names the completion it was asked for.

    The wording fallback for when the prompt's token count is unknown.
    """
    lowered = text.lower()
    return any(marker in lowered for marker in _BUDGET_MARKERS)


def tokenize_body(body: Mapping[str, Any], model: str | None) -> dict[str, Any] | None:
    """The ``/tokenize`` body counting *body*'s prompt, or ``None``.

    *body* is a prepared request: Chat Completions, Completions, or SGLang's
    native ``/generate`` body (``text``). A chat prompt is rendered by the
    engine with the template options the request carries; a completion or
    native prompt is a string. Anything else is not counted.
    """
    request: dict[str, Any] = {}
    if model is not None:
        request["model"] = model
    messages = body.get("messages")
    prompt = body.get("prompt")
    text = body.get("text")
    if isinstance(text, str):
        # Native /generate: SGLang tokenizes ``text`` with special tokens,
        # as its /tokenize does for a ``prompt`` (add_special_tokens=True).
        request["prompt"] = text
        return request
    if isinstance(messages, list):
        for key in _CHAT_PROMPT_KEYS:
            if body.get(key) is not None:
                request[key] = body[key]
        extra = body.get("extra_body")
        if isinstance(extra, Mapping):
            kwargs = extra.get("chat_template_kwargs")
            if kwargs is not None:
                request["chat_template_kwargs"] = kwargs
        return request
    if isinstance(prompt, str):
        request["prompt"] = prompt
        return request
    return None


def tokenize_url(base_url: str) -> str:
    """The engine's ``/tokenize`` beside an OpenAI-compatible *base_url*.

    SGLang and vLLM both serve it at the root, beside ``/v1``.
    """
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return f"{root}/tokenize"


async def count_prompt_tokens(
    connection: object, body: Mapping[str, Any], *, credential: str | None = None
) -> int | None:
    """The prompt tokens *body* sends, as the engine behind *connection* counts.

    *connection* is the model's SDK client or native HTTP connection.
    ``None`` when the body is
    not countable or the engine does not answer with a count; the caller then
    sends the request unsized. Raises :class:`TokenizeUnsupported` when the
    engine has no such route.
    """
    model = body.get("model")
    request = tokenize_body(body, model if isinstance(model, str) else None)
    if request is None:
        return None
    try:
        if isinstance(connection, httpx.AsyncClient):
            client = connection
            headers = {}
            if credential is not None:
                headers["Authorization"] = f"Bearer {credential}"
            response = await client.post(
                tokenize_url(str(client.base_url)), headers=headers, json=request
            )
            response.raise_for_status()
        else:
            post = getattr(connection, "post", None)
            base_url = getattr(connection, "base_url", None)
            if not callable(post) or base_url is None:
                return None
            response = await post(
                tokenize_url(str(base_url)), body=request, cast_to=httpx.Response
            )
        count = response.json().get("count")
    except (openai.APIStatusError, httpx.HTTPStatusError) as exc:
        if exc.response.status_code in _NO_ROUTE:
            raise TokenizeUnsupported(str(exc)) from exc
        logger.debug("Prompt token count unavailable: {}", exc)
        return None
    except Exception as exc:  # noqa: BLE001 - unknown, never a failure
        logger.debug("Prompt token count unavailable: {}", exc)
        return None
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None
    return count
