"""Output budget: the arithmetic, the wording fallback and the engine's count.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

from collections.abc import Callable

import httpx
import openai
import pytest

from sieval.core.models.budget import (
    OutputBudget,
    TokenizeUnsupported,
    WindowSizing,
    budget_record,
    count_prompt_tokens,
    is_budget_overflow_text,
    is_clamped,
    size_budget,
    tokenize_body,
    tokenize_url,
)
from sieval.core.models.overflow import (
    OverflowScope,
    is_context_overflow_text,
    overflow_scope,
)
from tests.unit.core.models.test_overflow import (
    SGLANG_INPUT,
    SGLANG_TOTAL,
    VLLM,
    _chat,
    _chat_ok,
    _Wire,
)
from tests.unit.core.models.test_overflow import wire as wire  # noqa: F401

VLLM_NEW = (
    "'max_tokens' or 'max_completion_tokens' is too large: 32768. This model's "
    "maximum context length is 32768 tokens and your request has 250 input "
    "tokens (32768 > 32768 - 250)."
)


class TestOutputBudget:
    def test_the_largest_budget_leaves_one_prompt_token(self):
        assert OutputBudget(32768, 2000).largest(32768) == 32768 - 1 - 2000
        assert OutputBudget(1024).largest(32768) == 1024
        assert OutputBudget(1024, 5000).largest(4096) == 0

    def test_the_identity_names_a_window_only_when_stated(self):
        assert OutputBudget(8).to_json() == {"max_tokens": 8, "reserve": 0}
        assert OutputBudget(8, 1, 40960).to_json() == {
            "max_tokens": 8,
            "reserve": 1,
            "window": 40960,
        }

    @pytest.mark.parametrize(
        "args",
        [(0,), (True,), (8, -1), (8, 0, 0), ("8",)],
    )
    def test_a_malformed_budget_is_refused(self, args):
        with pytest.raises(ValueError, match="OutputBudget"):
            OutputBudget(*args)

    def test_a_malformed_sizing_is_refused(self):
        with pytest.raises(ValueError, match="WindowSizing.window"):
            WindowSizing(0)
        with pytest.raises(ValueError, match="WindowSizing.reserve"):
            WindowSizing(8, -1)


class TestArithmetic:
    def test_the_ceiling_when_the_window_holds_it(self):
        assert size_budget(2048, 100, WindowSizing(32768, 16)) == 2048

    def test_what_the_window_leaves_otherwise(self):
        assert size_budget(32768, 250, WindowSizing(32768, 2000)) == 30518

    def test_nothing_left_is_under_one(self):
        assert size_budget(8, 4096, WindowSizing(4096)) < 1

    def test_a_record_says_whether_the_window_cut_it(self):
        sizing = WindowSizing(32768, 2000)
        cut = budget_record(ceiling=32768, sent=30518, prompt_tokens=250, sizing=sizing)
        whole = budget_record(ceiling=8, sent=8, prompt_tokens=250, sizing=sizing)
        assert is_clamped(cut)
        assert not is_clamped(whole)
        assert not is_clamped(None)
        assert not is_clamped({"sent": "1", "max_tokens": 2})


class TestWording:
    @pytest.mark.parametrize("message", [SGLANG_TOTAL, VLLM, VLLM_NEW])
    def test_a_refusal_naming_the_completion_is_the_budgets(self, message):
        assert is_context_overflow_text(message)
        assert is_budget_overflow_text(message)

    def test_a_prompt_longer_than_the_window_is_not(self):
        assert not is_budget_overflow_text(SGLANG_INPUT)


class TestTokenizeBody:
    def test_a_chat_body_keeps_what_renders_its_prompt(self):
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function"}],
            "max_tokens": 9,
            "temperature": 0.5,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        assert tokenize_body(body, "m") == {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function"}],
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def test_a_completion_body_sends_its_prompt(self):
        assert tokenize_body({"prompt": "x", "max_tokens": 9}, None) == {"prompt": "x"}

    def test_a_native_body_sends_its_text_as_the_prompt(self):
        """SGLang's /generate body; its /tokenize encodes a prompt the same way."""
        assert tokenize_body({"text": "x", "sampling_params": {}}, None) == {
            "prompt": "x"
        }

    def test_anything_else_is_not_counted(self):
        assert tokenize_body({"prompt": [1, 2]}, "m") is None

    @pytest.mark.parametrize(
        ("base", "url"),
        [
            ("http://e:30000/v1", "http://e:30000/tokenize"),
            ("http://e:30000/v1/", "http://e:30000/tokenize"),
            ("https://gw/x/v1", "https://gw/x/tokenize"),
            ("http://e:8000", "http://e:8000/tokenize"),
        ],
    )
    def test_the_route_is_beside_v1(self, base, url):
        assert tokenize_url(base) == url


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        base_url="http://engine/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


_CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class TestCount:
    @pytest.mark.anyio
    async def test_the_engine_counts_the_prompt(self):
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"count": 7, "max_model_len": 9})

        assert await count_prompt_tokens(_client(handler), _CHAT) == 7
        assert str(seen[0].url) == "http://engine/tokenize"
        assert seen[0].headers["authorization"] == "Bearer k"

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [404, 405])
    async def test_no_route_stops_the_asking(self, status):
        client = _client(lambda _: httpx.Response(status, json={}))
        with pytest.raises(TokenizeUnsupported):
            await count_prompt_tokens(client, _CHAT)

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(400, json={"error": {"message": "bad"}}),
            httpx.Response(200, json={"count": -1}),
            httpx.Response(200, json={"count": True}),
            httpx.Response(200, json={"count": [3]}),
            httpx.Response(200, text="not json"),
        ],
    )
    async def test_anything_else_is_unknown(self, response):
        client = _client(lambda _: response)
        assert await count_prompt_tokens(client, _CHAT) is None

    @pytest.mark.anyio
    async def test_a_connection_without_a_client_is_unknown(self):
        assert await count_prompt_tokens(object(), _CHAT) is None

    @pytest.mark.anyio
    async def test_an_uncountable_body_asks_nothing(self):
        def handler(_: httpx.Request) -> httpx.Response:
            raise AssertionError("asked")

        assert await count_prompt_tokens(_client(handler), {"prompt": [1]}) is None


class TestAnEngineThatCannotCount:
    @pytest.mark.anyio
    async def test_its_requests_carry_the_ceiling_unsized(
        self,
        wire: _Wire,  # noqa: F811
    ):
        import json

        wire.responses = [_chat_ok(), _chat_ok()]
        model = _chat()
        scope = OverflowScope(model, sizing=WindowSizing(64, 0))
        with overflow_scope(scope):
            first = await model.agenerate("hi", max_tokens=512)
            await model.agenerate("hi", max_tokens=512)
        # No /tokenize was asked, once or twice: the engine is unknown.
        assert [r.url.path for r in wire.requests] == ["/v1/chat/completions"] * 2
        assert json.loads(wire.requests[0].content)["max_tokens"] == 512
        assert first.budget is None

    @pytest.mark.anyio
    async def test_a_model_not_under_test_is_never_sized(
        self,
        wire: _Wire,  # noqa: F811
    ):
        wire.responses = [_chat_ok()]
        judge = _chat()
        scope = OverflowScope(object(), sizing=WindowSizing(64, 0))
        with overflow_scope(scope):
            output = await judge.agenerate("hi", max_tokens=512)
        assert output.budget is None


def test_policy_preserves_legacy_identity_and_reasoning():
    from sieval.core.models.budget import TokenBudgetPolicy

    assert (
        TokenBudgetPolicy(8192, reserve=32).to_json()
        == OutputBudget(8192, 32).to_json()
    )
    policy = TokenBudgetPolicy(8192, 32768)
    assert policy.to_json() != OutputBudget(8192).to_json()
    sizing = policy.sizing(65536)
    assert size_budget(8192, 4096, sizing) == 8192
    assert size_budget(8192, 30000, sizing) == 2768
    with pytest.raises(ValueError, match="reasoning"):
        size_budget(8192, 30720, sizing, reasoning_budget=2048)
    assert size_budget(8192, 30719, sizing, reasoning_budget=2048) == 2049


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"max_total_tokens": True},
        {"max_new_tokens": 0},
        {"max_new_tokens": 8, "max_total_tokens": "10"},
    ],
)
def test_policy_rejects_invalid_bounds(spec):
    from sieval.core.models.budget import TokenBudgetPolicy

    with pytest.raises(ValueError):
        TokenBudgetPolicy(**spec)


def test_reasoning_config_survives_the_request_builder():
    model = _chat().with_args(reasoning={"budget_tokens": 1024})
    request = model._build_generate_request("hi", n=3)
    assert request.sampling.n == 3
    assert request.reasoning.budget_tokens == 1024
    assert request.reasoning.effort is None
