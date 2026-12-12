"""One record per model request attempt, observed below every retry loop.

Every model client is a :class:`RecordingAsyncClient`, sitting under whichever
loop retries -- the OpenAI SDK's, or its own copy of it for ``async_http_json``
-- so each HTTP attempt is seen. Two context variables say whose request it is:

* :func:`stage_scope` -- set by the runner around one stage of one sample;
* :func:`observe_call` -- set by ``Model.arun`` around one model call.

With either unset nothing is recorded. A record holds no credential, header or
body, and feeds no identity, digest or ``model_calls[]``. Of an error body it
keeps only the provider's own error code (:func:`provider_error_code`). A third,
:func:`request_timeout_scope`, carries a call's ``timeout`` to every try.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

import asyncio
import contextvars
import email.utils
import inspect
import json
import math
import random
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import anyio
import httpx
from openai import DefaultAsyncHttpxClient

from sieval.core.types import JSONValue

from ._legacy_bridge import ModelCallMeta
from ._shared import thaw_json_mapping
from .ir import Response, UsageStats, is_filtered_finish_reason
from .overflow import CONTEXT_OVERFLOW, context_overflow_message
from .subject import EvalSubject, SubjectMeta

#: Outcome of a 2xx attempt whose every choice a provider's filter withheld.
CONTENT_FILTERED = "content_filtered"

#: Headers a provider may name its request id under, in lookup order.
REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid")

_TIMEOUT_PHASE_BY_TYPE: tuple[tuple[type[httpx.TimeoutException], str], ...] = (
    (httpx.ConnectTimeout, "connect"),
    (httpx.ReadTimeout, "read"),
    (httpx.WriteTimeout, "write"),
    (httpx.PoolTimeout, "pool"),
)


def timeout_phase(exc: BaseException) -> str | None:
    """The ``httpx`` phase that timed out behind *exc*, if one did.

    Follows ``__cause__`` only: the OpenAI SDK raises ``APITimeoutError``
    *from* the ``httpx`` error; an unrelated ``__context__`` is not a cause.
    """

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for timeout_type, phase in _TIMEOUT_PHASE_BY_TYPE:
            if isinstance(current, timeout_type):
                return phase
        current = current.__cause__
    return None


#: The OpenAI SDK's limits, for every model client. httpx's default of 100
#: silently queued requests past it, whatever ``concurrency_limit`` said.
DEFAULT_CONNECTION_LIMITS = httpx.Limits(
    max_connections=1000, max_keepalive_connections=100
)

#: The OpenAI SDK's backoff: 0.5s doubling, capped at 8s; ``retry-after``
#: obeyed within (0, 60] seconds.
INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0
MAX_RETRY_AFTER = 60.0


def should_retry(response: httpx.Response) -> bool:
    """The OpenAI SDK's rule: ``x-should-retry`` if sent, else 408/409/429/5xx."""

    header = response.headers.get("x-should-retry")
    if header == "true":
        return True
    if header == "false":
        return False
    status = response.status_code
    return status in (408, 409, 429) or status >= 500


def retry_delay(
    max_retries: int,
    remaining: int,
    headers: httpx.Headers | None,
) -> float:
    """Seconds before the next try, on the OpenAI SDK's schedule and jitter."""

    retry_after = _retry_after_s(headers) if headers is not None else None
    if retry_after is not None and 0 < retry_after <= MAX_RETRY_AFTER:
        return retry_after
    taken = min(max_retries - remaining, 1000)
    delay = min(INITIAL_RETRY_DELAY * pow(2.0, taken), MAX_RETRY_DELAY)
    return max(delay * (1 - 0.25 * random.random()), 0.0)


def _retry_after_s(headers: httpx.Headers) -> float | None:
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return float(value) / scale
        except ValueError:
            pass
    when = email.utils.parsedate_tz(headers.get("retry-after") or "")
    if when is None:
        return None
    return float(email.utils.mktime_tz(when) - time.time())


class RequestSink(Protocol):
    """Where a run's attempt records go."""

    def role_of(
        self, model_meta: Mapping[str, object], *, key: str | None = None
    ) -> str:
        """``subject``, a judge role, or ``unknown``."""
        ...

    def record(self, line: dict[str, JSONValue]) -> None:
        """Accept one attempt record; must not block."""
        ...


class LimiterLoad(Protocol):
    """What a request record reads off a limiter."""

    @property
    def borrowed_tokens(self) -> int: ...

    @property
    def total_tokens(self) -> float: ...


def limiter_snapshot(limiter: LimiterLoad) -> dict[str, JSONValue]:
    """``{"borrowed", "total"}``; an unbounded total is ``None``."""

    total = limiter.total_tokens
    return {
        "borrowed": limiter.borrowed_tokens,
        "total": None if math.isinf(total) else int(total),
    }


@dataclass
class StageScope:
    """One stage of one sample, as the runner entered it."""

    sink: RequestSink | None
    task: str
    run: str | None
    stage: str
    sample_id: str | int
    iteration: int
    repeat_index: int | None
    #: Limiters the stage holds, by name.
    limiters: Mapping[str, LimiterLoad]
    #: The run's ``time.monotonic()`` start, the base of ``offset_s``.
    run_start: float
    _calls: int = 0
    _model_calls: dict[int, ModelCallMeta] = field(default_factory=dict)

    @property
    def model_calls(self) -> list[ModelCallMeta]:
        """Completed calls in entry order, independent of response timing."""

        return [self._model_calls[index] for index in sorted(self._model_calls)]

    def next_call(self) -> int:
        self._calls += 1
        return self._calls


@dataclass
class _Attempt:
    number: int
    started_at: float
    started: float
    in_flight: dict[str, JSONValue]
    ended: float | None = None
    status: int | None = None
    error: str | None = None
    outcome: str | None = None
    error_code: str | None = None
    request_id: str | None = None
    retry_after_header_s: float | None = None
    #: When the request headers went out (httpcore's trace).
    sent: float | None = None
    reasoning_effort: dict[str, JSONValue] | None = None
    on_end: Callable[[], None] | None = field(default=None, repr=False)

    phases: dict[str, float] = field(default_factory=dict)
    _starts: dict[str, float] = field(default_factory=dict)
    _timer: asyncio.TimerHandle | None = None

    def monitor(self) -> None:
        """Measure timer lateness on asyncio, including stalls ending before a tick."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._timer = loop.call_later(0.1, self._tick)

    def _tick(self) -> None:
        self._lag()
        self.monitor()

    def _lag(self) -> None:
        if self._timer is not None:
            late = asyncio.get_running_loop().time() - self._timer.when()
            if late >= 0:
                self.phases["loop_lag_max_s"] = max(
                    late, self.phases.get("loop_lag_max_s", 0)
                )
            self._timer.cancel()
            self._timer = None

    def record(self, name: str) -> None:
        # Dispatch includes pool wait. HTTP/2 stream allocation and proxy setup
        # can also precede sending, so never label the residual as pure pool time.
        now = time.monotonic()
        op, _, state = name.rpartition(".")
        step = op.rsplit(".", 1)[-1]
        if state == "started":
            if step in ("connect_tcp", "send_request_headers", "connect_unix_socket"):
                self.phases.setdefault("dispatch_s", now - self.started)
            if step == "send_request_headers" and self.sent is None:
                self.sent = now
            if step in ("connect_tcp", "start_tls"):
                self._starts[step] = now
        elif state in ("complete", "failed") and step in self._starts:
            key = "tcp_s" if step == "connect_tcp" else "tls_s"
            self.phases[key] = self.phases.get(key, 0) + (now - self._starts.pop(step))
        elif step == "receive_response_headers" and state == "complete":
            self.phases.setdefault("headers_s", now - self.started)

    def ok(self) -> bool:
        return self.outcome in ("2xx", CONTENT_FILTERED) and self.error is None

    def end(self) -> None:
        """Stamp the end once, and leave the connection's in-flight count."""

        if self.ended is not None:
            return
        self.ended = time.monotonic()
        self._lag()
        if self.on_end is not None:
            self.on_end()


@dataclass
class CallScope:
    """One model call and its attempts, recorded when it ends."""

    stage: StageScope
    call: int
    role: str
    phase: str
    model: dict[str, JSONValue]
    n: int
    limiters: Mapping[str, LimiterLoad]
    entered: float
    queue_s: float | None = None
    usage: UsageStats | Mapping[str, JSONValue] | None = None
    call_meta_model: SubjectMeta | None = None
    call_meta_key: str | None = None
    model_call: ModelCallMeta | None = None
    attempts: list[_Attempt] = field(default_factory=list)

    def record(
        self,
        *,
        usage: UsageStats | Mapping[str, JSONValue] | None = None,
        request_params: Mapping[str, JSONValue] | None = None,
        response_model: str | None = None,
    ) -> None:
        """Attach the subject call's result metadata for stage records and profiling."""

        if self.call_meta_model is None:
            raise RuntimeError("call.record() is available only inside subject_call()")
        if self.model_call is not None:
            raise RuntimeError("call.record() may be called only once per subject call")
        model_call: ModelCallMeta = {"model": dict(self.call_meta_model)}
        if self.call_meta_key is not None:
            model_call["call_key"] = self.call_meta_key
        normalized_usage = _usage_json(usage)
        if normalized_usage is not None:
            model_call["usage"] = normalized_usage
            self.usage = normalized_usage
        if request_params is not None:
            model_call["request_params"] = thaw_json_mapping(
                request_params, "request_params"
            )
        if response_model is not None:
            model_call["response_model"] = response_model
        self.model_call = model_call

    def mark_context_overflow(self, exc: BaseException) -> None:
        """Label the last attempt when *exc* refused the prompt as too long.

        Its own outcome, so ``outcomes`` still partitions attempts: the refusal
        counts once, under ``context_overflow`` rather than its status. The
        status and ``error_code`` stay the ones the server sent.
        """

        if not self.attempts or context_overflow_message(exc) is None:
            return
        attempt = self.attempts[-1]
        attempt.outcome = CONTEXT_OVERFLOW
        if attempt.error is None:
            attempt.error = f"exception::{type(exc).__name__}"

    def mark_content_filtered(self, response: Response) -> None:
        """Label the last attempt when a filter withheld every choice of *response*.

        A filtered reply arrives as a 2xx carrying no answer, and retrying it does
        not help, so it counts under its own outcome rather than ``2xx``. Its
        status and usage stay recorded. One answered choice of ``n`` keeps
        ``2xx``. See :func:`~sieval.core.models.ir.is_filtered_finish_reason`.
        """

        reasons = response.finish_reasons
        if not self.attempts or not reasons:
            return
        attempt = self.attempts[-1]
        if attempt.outcome != "2xx":
            return
        sources = response.finish_reason_sources or (None,) * len(reasons)
        if all(map(is_filtered_finish_reason, reasons, sources)):
            attempt.outcome = CONTENT_FILTERED

    def admitted(self) -> None:
        """Mark the call through every limiter; the wait is ``queue_s``."""

        self.queue_s = time.monotonic() - self.entered

    def begin_attempt(self, connection_in_flight: int) -> _Attempt:
        in_flight: dict[str, JSONValue] = {
            name: limiter_snapshot(limiter)
            for name, limiter in (*self.stage.limiters.items(), *self.limiters.items())
        }
        in_flight["connection"] = {"borrowed": connection_in_flight, "total": None}
        attempt = _Attempt(
            number=len(self.attempts) + 1,
            started_at=time.time(),
            started=time.monotonic(),
            in_flight=in_flight,
        )
        self.attempts.append(attempt)
        return attempt

    def lines(self) -> Iterator[dict[str, JSONValue]]:
        stage = self.stage
        usage = _usage_json(self.usage)
        last = len(self.attempts)
        for index, attempt in enumerate(self.attempts):
            ended = attempt.ended if attempt.ended is not None else attempt.started
            following = self.attempts[index + 1] if index + 1 < last else None
            yield {
                "run": stage.run,
                "task": stage.task,
                "phase": self.phase,
                "role": self.role,
                "model": self.model,
                "stage": stage.stage,
                "sample_id": stage.sample_id,
                "iteration": stage.iteration,
                "repeat_index": stage.repeat_index,
                "call": self.call,
                "n": self.n,
                "attempt": attempt.number,
                "attempts": last,
                "started_at": _iso(attempt.started_at),
                "ended_at": _iso(attempt.started_at + (ended - attempt.started)),
                "offset_s": round(attempt.started - stage.run_start, 6),
                "phases": {k: round(v, 6) for k, v in attempt.phases.items()},
                "latency_s": round(ended - attempt.started, 6),
                # Part of `latency_s` before the headers went out; `None` if never.
                "connect_s": (
                    round(attempt.sent - attempt.started, 6)
                    if attempt.sent is not None
                    else None
                ),
                # The call's limiter wait, on its first attempt only.
                "queue_s": (
                    round(self.queue_s, 6)
                    if index == 0 and self.queue_s is not None
                    else None
                ),
                "status": attempt.status,
                "outcome": attempt.outcome,
                "error": attempt.error,
                "error_code": attempt.error_code,
                "request_id": attempt.request_id,
                **(
                    {"reasoning_effort": attempt.reasoning_effort}
                    if attempt.reasoning_effort is not None
                    else {}
                ),
                "retry_after_s": (
                    round(following.started - ended, 6)
                    if following is not None
                    else None
                ),
                "retry_after_header_s": attempt.retry_after_header_s,
                "usage": usage if index == last - 1 and attempt.ok() else None,
                "in_flight": attempt.in_flight,
            }


def _usage_json(
    usage: UsageStats | Mapping[str, JSONValue] | None,
) -> dict[str, JSONValue] | None:
    if usage is None:
        return None
    if isinstance(usage, UsageStats):
        return {key: value for key, value in asdict(usage).items() if value is not None}
    return {key: value for key, value in usage.items() if value is not None}


_STAGE: contextvars.ContextVar[StageScope | None] = contextvars.ContextVar(
    "sieval_request_stage", default=None
)


def record_reasoning_effort(requested: str | None, reported: str | None) -> None:
    """Attach the terminal echo only to the attempt that produced it."""
    call = _CALL.get()
    if call is not None and call.attempts:
        call.attempts[-1].reasoning_effort = {
            "requested": requested,
            "reported": reported,
        }


_CALL: contextvars.ContextVar[CallScope | None] = contextvars.ContextVar(
    "sieval_request_call", default=None
)
_REQUEST_TIMEOUT: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "sieval_request_timeout", default=None
)


@contextmanager
def request_timeout_scope(seconds: float | None) -> Iterator[None]:
    """Give every HTTP try inside *seconds* for ``read``, ``write`` and ``pool``.

    ``connect`` stays the client's, so an unroutable endpoint still fails fast.
    ``None`` keeps the client's phases.
    """

    token = _REQUEST_TIMEOUT.set(seconds)
    try:
        yield
    finally:
        _REQUEST_TIMEOUT.reset(token)


def request_timeout_seconds(value: object, where: str = "timeout") -> float | None:
    """*value* as a request ``timeout`` in seconds; ``None`` when unset."""

    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{where} must be a positive number of seconds, got {value!r}")
    return float(value)


def _with_request_timeout(request: httpx.Request, seconds: float) -> None:
    """Set *request*'s ``read``, ``write`` and ``pool`` timeouts to *seconds*."""

    current = request.extensions.get("timeout")
    phases = dict(current) if isinstance(current, Mapping) else {}
    phases.update(read=seconds, write=seconds, pool=seconds)
    phases.setdefault("connect", seconds)
    request.extensions = {**request.extensions, "timeout": phases}


@contextmanager
def stage_scope(scope: StageScope | None) -> Iterator[None]:
    """Attribute every model call made inside to *scope* (``None``: record none)."""

    token = _STAGE.set(scope)
    try:
        yield
    finally:
        _STAGE.reset(token)


@contextmanager
def observe_call(
    *,
    model_meta: Callable[[], Mapping[str, object]],
    model: Mapping[str, JSONValue],
    n: int,
    limiters: Mapping[str, LimiterLoad],
    call_meta_model: SubjectMeta | None = None,
    call_meta_key: str | None = None,
) -> Iterator[CallScope | None]:
    """Open one call in the current stage; ``None`` outside a run.

    On exit, raised or not, the call's attempts go to the stage's sink.
    """

    stage = _STAGE.get()
    if stage is None or (stage.sink is None and call_meta_model is None):
        yield None
        return
    metadata = model_meta()
    role = "unknown"
    if stage.sink is not None:
        role = (
            stage.sink.role_of(metadata)
            if call_meta_key is None
            else stage.sink.role_of(metadata, key=call_meta_key)
        )
    call = CallScope(
        stage=stage,
        call=stage.next_call(),
        role=role,
        # A judge called from `infer` is still a judge.
        phase=stage.stage if role in ("subject", "unknown") else "judge",
        model=dict(model),
        n=n,
        limiters=limiters,
        entered=time.monotonic(),
        call_meta_model=call_meta_model,
        call_meta_key=call_meta_key,
    )
    token = _CALL.set(call)
    try:
        yield call
    except BaseException as exc:
        call.mark_context_overflow(exc)
        raise
    finally:
        _CALL.reset(token)
        # A streamed body never closed ends with its call.
        for attempt in call.attempts:
            attempt.end()
        if call.model_call is not None:
            stage._model_calls[call.call] = call.model_call
        if stage.sink is not None:
            for line in call.lines():
                stage.sink.record(line)


@dataclass(frozen=True)
class SubjectCall:
    """Metadata hook for one external subject call."""

    _scope: CallScope | None = field(repr=False)

    def record(
        self,
        *,
        usage: UsageStats | Mapping[str, JSONValue] | None = None,
        request_params: Mapping[str, JSONValue] | None = None,
        response_model: str | None = None,
    ) -> None:
        """Record a completed subject call when a SiEval stage is active."""

        if self._scope is not None:
            self._scope.record(
                usage=usage,
                request_params=request_params,
                response_model=response_model,
            )


@contextmanager
def subject_call(subject: EvalSubject, *, n: int = 1) -> Iterator[SubjectCall]:
    """Record one external subject call inside the runner's current stage.

    The task/stage limiters are already held by the runner. HTTP retries and
    attempts are recorded by a :class:`RecordingAsyncClient` used in this scope.
    """

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be an integer >= 1")
    metadata = subject.subject_meta()
    name = metadata.get("model")
    if not isinstance(name, str) or not name:
        raise TypeError("subject.subject_meta() must include a non-empty 'model' name")
    key = subject.call_key()
    if not isinstance(key, str) or not key:
        raise TypeError("subject.call_key() must return a non-empty string")

    with observe_call(
        model_meta=lambda: metadata,
        model={"id": name},
        n=n,
        limiters={},
        call_meta_model=metadata,
        call_meta_key=key,
    ) as scope:
        if scope is not None:
            scope.admitted()
        yield SubjectCall(scope)


def stage_model_calls() -> tuple[ModelCallMeta, ...]:
    """Return subject call metadata recorded in the current stage scope."""

    stage = _STAGE.get()
    return tuple(stage.model_calls) if stage is not None else ()


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def request_id_of(response: httpx.Response) -> str | None:
    for name in REQUEST_ID_HEADERS:
        value = response.headers.get(name)
        if value:
            return value[:200]
    return None


def retry_after_header_s(response: httpx.Response) -> float | None:
    """The delay the server asked for, in seconds."""

    return _retry_after_s(response.headers)


def status_outcome(status: int) -> str:
    """``2xx``, an error status as itself (``"401"``), else ``other``.

    A refused over-long prompt becomes ``context_overflow`` when its call ends
    (``CallScope.mark_context_overflow``), and a filtered 2xx reply
    ``content_filtered`` once parsed (``CallScope.mark_content_filtered``).
    """

    if 200 <= status < 300:
        return "2xx"
    if status >= 400:
        return str(status)
    return "other"


#: One token, so never free text.
_ERROR_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
#: Placeholders some gateways write for "no code".
_NO_CODE = frozenset({"none", "null", "undefined"})


def provider_error_code(body: bytes) -> str | None:
    """The provider's own code for an error *body*, or ``None``.

    Tried in order: ``error.status`` (Google), ``error.code`` (OpenAI),
    ``error.type`` (Anthropic); with no ``error`` object, the top-level
    ``code`` then ``type`` (vLLM, SGLang). A value counts only as one short
    token that is not an HTTP status; the message is never read.
    """

    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        candidates = (error.get("status"), error.get("code"), error.get("type"))
    else:
        candidates = (payload.get("code"), payload.get("type"))
    for value in candidates:
        code = _error_code(value)
        if code is not None:
            return code
    return None


def _error_code(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    code = str(value).strip()
    if (
        _ERROR_CODE.fullmatch(code) is None
        or code.lower() in _NO_CODE
        # Any HTTP status, this one or a wrapped upstream's, says nothing new.
        or (code.isdigit() and 100 <= int(code) <= 599)
    ):
        return None
    return code


def error_outcome(exc: BaseException) -> tuple[str, str]:
    """``(error, outcome)`` for an attempt that raised; class names only."""

    if isinstance(exc, anyio.get_cancelled_exc_class()):
        return "cancelled", "cancelled"
    phase = timeout_phase(exc)
    if phase is not None:
        return f"timeout::{phase}", f"timeout_{phase}"
    error = f"exception::{type(exc).__name__}"
    if isinstance(exc, httpx.TransportError):
        return error, "connection_error"
    return error, "other"


def _finish_error(attempt: _Attempt, exc: BaseException) -> None:
    if attempt.ended is not None:
        return
    attempt.error, outcome = error_outcome(exc)
    # A body that broke after its status arrived keeps the status.
    if attempt.outcome is None or attempt.outcome == "2xx":
        attempt.outcome = outcome
    attempt.end()


def _finish_response(attempt: _Attempt, response: httpx.Response) -> None:
    attempt.status = response.status_code
    attempt.outcome = status_outcome(response.status_code)
    attempt.request_id = request_id_of(response)
    if attempt.outcome != "2xx":
        attempt.retry_after_header_s = retry_after_header_s(response)


class _AttemptStream(httpx.AsyncByteStream):
    """A streamed body that ends its attempt when read out or closed."""

    def __init__(self, inner: httpx.AsyncByteStream, attempt: _Attempt) -> None:
        self._inner = inner
        self._attempt = attempt

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                received = time.monotonic()
                phases = self._attempt.phases
                phases.setdefault("first_chunk_s", received - self._attempt.started)
                try:
                    yield chunk
                finally:
                    phases["consumer_s"] = phases.get("consumer_s", 0) + (
                        time.monotonic() - received
                    )
        except BaseException as exc:
            _finish_error(self._attempt, exc)
            raise
        self._attempt.end()

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._attempt.end()


def _sent_trace(
    attempt: _Attempt, inner: Callable[..., object] | None
) -> Callable[[str, dict], Awaitable[None]]:
    """An httpcore ``trace`` stamping when the headers go out, then *inner*."""

    async def trace(name: str, info: dict) -> None:
        attempt.record(name)
        if inner is not None:
            result = inner(name, info)
            if inspect.isawaitable(result):
                await result

    return trace


class RecordingAsyncClient(httpx.AsyncClient):
    """``httpx.AsyncClient`` that records each try inside an open call.

    *max_retries* retries as the OpenAI SDK does (:func:`should_retry`,
    :func:`retry_delay`); the transport must not retry on its own.
    """

    def __init__(self, *, max_retries: int = 0, **kwargs: object) -> None:
        kwargs.setdefault("limits", DEFAULT_CONNECTION_LIMITS)
        kwargs.setdefault("follow_redirects", True)
        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        if isinstance(max_retries, bool) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self._max_retries = max_retries
        self._in_flight = 0

    async def send(
        self,
        request: httpx.Request,
        *,
        stream: bool = False,
        **kwargs: object,
    ) -> httpx.Response:
        seconds = _REQUEST_TIMEOUT.get()
        if seconds is not None:
            _with_request_timeout(request, seconds)
        retries_taken = 0
        while True:
            remaining = self._max_retries - retries_taken
            try:
                response = await self._send_once(request, stream=stream, **kwargs)
            except httpx.TransportError:
                if remaining <= 0:
                    raise
                await anyio.sleep(retry_delay(self._max_retries, remaining, None))
                retries_taken += 1
                continue
            if remaining > 0 and response.is_error and should_retry(response):
                await response.aclose()
                await anyio.sleep(
                    retry_delay(self._max_retries, remaining, response.headers)
                )
                retries_taken += 1
                continue
            return response

    async def _send_once(
        self,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: object,
    ) -> httpx.Response:
        call = _CALL.get()
        if call is None:
            return await super().send(request, stream=stream, **kwargs)  # ty: ignore[invalid-argument-type]
        self._in_flight += 1
        attempt = call.begin_attempt(self._in_flight)
        attempt.on_end = self._leave
        attempt.monitor()
        # Restored after the try: a retry of this request must not chain onto
        # this attempt's trace and stamp it again.
        extensions = request.extensions
        request.extensions = {
            **extensions,
            "trace": _sent_trace(attempt, extensions.get("trace")),
        }
        try:
            response = await super().send(request, stream=stream, **kwargs)  # ty: ignore[invalid-argument-type]
        except BaseException as exc:
            _finish_error(attempt, exc)
            raise
        finally:
            request.extensions = extensions
        _finish_response(attempt, response)
        if response.is_error:
            # Read once so every attempt, retried or not, records its code;
            # the final caller reuses the cached bytes.
            try:
                await response.aread()
            except BaseException as exc:
                _finish_error(attempt, exc)
                await response.aclose()
                raise
            attempt.error_code = provider_error_code(response.content)
        # An error status ends here: a retry loop closes its body only after
        # the backoff, which would bill the wait as latency.
        if stream and attempt.outcome == "2xx":
            response.stream = _AttemptStream(
                response.stream,  # ty: ignore[invalid-argument-type]
                attempt,
            )
        else:
            attempt.end()
        return response

    def _leave(self) -> None:
        self._in_flight -= 1


class RecordingOpenAIClient(RecordingAsyncClient, DefaultAsyncHttpxClient):
    """The OpenAI SDK's default client, recorded; the SDK retries above it."""
