"""KV admission: requests wait for room by the tokens they may hold.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

from typing import Any
from unittest.mock import patch

import anyio
import httpx
import pytest

from sieval.core.models import SglangGenModel
from sieval.core.models.admission import (
    AdaptiveTokenBudget,
    EngineLoad,
    PendingTokenBudget,
    TokenBudget,
)


class TestWeight:
    def test_a_request_holds_n_sequences_of_its_output_and_headroom(self) -> None:
        budget = TokenBudget(1000, context=32768, headroom=4096)
        assert budget.weight(8, 28672) == 8 * 32768
        assert budget.weight(1, 1024) == 1024 + 4096
        assert budget.weight(4, None) == 4 * 32768

    @pytest.mark.parametrize("n", [0, -1, True])
    def test_a_bad_n_is_refused(self, n: Any) -> None:
        with pytest.raises(ValueError, match="n must be an integer >= 1"):
            TokenBudget(10, context=10).weight(n, 1)

    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"capacity": 0, "context": 1}, "capacity"),
            ({"capacity": 1, "context": 0}, "context"),
            ({"capacity": 1, "context": 1, "headroom": -1}, "headroom"),
        ],
    )
    def test_bad_sizes_are_refused(self, kwargs: dict[str, int], name: str) -> None:
        with pytest.raises(ValueError, match=f"^{name} must be"):
            TokenBudget(**kwargs)

    def test_a_bad_reservation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="^tokens must be"):
            TokenBudget(10, context=10).reserve(0)


class TestAdmission:
    @pytest.mark.anyio
    async def test_requests_wait_until_their_tokens_fit(self) -> None:
        budget = TokenBudget(100, context=100)
        order: list[str] = []
        release = anyio.Event()

        async def hold(name: str, tokens: int) -> None:
            async with budget.reserve(tokens):
                order.append(name)
                await release.wait()

        async with anyio.create_task_group() as tg:
            tg.start_soon(hold, "a", 60)
            await anyio.wait_all_tasks_blocked()
            tg.start_soon(hold, "b", 60)
            await anyio.wait_all_tasks_blocked()
            assert order == ["a"]
            assert budget.borrowed_tokens == 60
            release.set()
        assert order == ["a", "b"]
        assert budget.borrowed_tokens == 0

    @pytest.mark.anyio
    async def test_admission_is_first_come_first_served(self) -> None:
        budget = TokenBudget(100, context=100)
        order: list[str] = []
        gates = {name: anyio.Event() for name in "abc"}

        async def hold(name: str, tokens: int) -> None:
            async with budget.reserve(tokens):
                order.append(name)
                await gates[name].wait()

        async with anyio.create_task_group() as tg:
            tg.start_soon(hold, "a", 90)
            await anyio.wait_all_tasks_blocked()
            tg.start_soon(hold, "b", 80)  # does not fit beside a
            await anyio.wait_all_tasks_blocked()
            tg.start_soon(hold, "c", 5)  # would fit, but b is first
            await anyio.wait_all_tasks_blocked()
            assert order == ["a"]
            gates["a"].set()
            await anyio.wait_all_tasks_blocked()
            assert order == ["a", "b", "c"]
            gates["b"].set()
            gates["c"].set()

    @pytest.mark.anyio
    async def test_a_request_larger_than_the_room_runs_alone(self) -> None:
        budget = TokenBudget(10, context=10)
        async with budget.reserve(50):
            assert budget.borrowed_tokens == 50

    @pytest.mark.anyio
    async def test_a_cancelled_waiter_leaves_the_queue(self) -> None:
        budget = TokenBudget(10, context=10)
        async with budget.reserve(10):
            with anyio.move_on_after(0.01):
                async with budget.reserve(5):
                    pytest.fail("admitted past the room")
        # The cancelled waiter is gone: the next request is admitted at once.
        with anyio.fail_after(1):
            async with budget.reserve(10):
                assert budget.borrowed_tokens == 10
        assert budget.borrowed_tokens == 0

    @pytest.mark.anyio
    async def test_a_cancelled_head_lets_the_next_waiter_in(self) -> None:
        budget = TokenBudget(10, context=10)
        admitted = anyio.Event()

        async def big(scope: anyio.CancelScope) -> None:
            with scope:
                async with budget.reserve(10):
                    pytest.fail("admitted past the room")

        async def small() -> None:
            async with budget.reserve(2):
                admitted.set()

        head = anyio.CancelScope()
        async with budget.reserve(5), anyio.create_task_group() as tg:
            tg.start_soon(big, head)
            await anyio.wait_all_tasks_blocked()
            tg.start_soon(small)  # fits, but waits behind big
            await anyio.wait_all_tasks_blocked()
            assert not admitted.is_set()
            head.cancel()
            with anyio.fail_after(1):
                await admitted.wait()

    @pytest.mark.anyio
    async def test_a_waiter_cancelled_as_it_is_admitted_gives_the_room_back(
        self,
    ) -> None:
        budget = TokenBudget(10, context=10)
        scope = anyio.CancelScope()

        async def wait() -> None:
            with scope:
                async with budget.reserve(10):
                    pytest.fail("ran after its cancellation")

        held = budget.reserve(10)
        await held.__aenter__()
        async with anyio.create_task_group() as tg:
            tg.start_soon(wait)
            await anyio.wait_all_tasks_blocked()
            scope.cancel()
            await held.__aexit__(None, None, None)  # admits the cancelled waiter
        assert (budget.borrowed_tokens, budget.total_tokens) == (0, 10)


class TestModelAdmission:
    @pytest.mark.anyio
    async def test_a_model_reserves_n_times_its_max_tokens(self) -> None:
        budget = TokenBudget(10_000, context=32768, headroom=0)
        seen: list[int] = []

        def engine(_: httpx.Request) -> httpx.Response:
            seen.append(budget.borrowed_tokens)
            return httpx.Response(
                200,
                json=[
                    {
                        "text": "o",
                        "meta_info": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "cached_tokens": 0,
                            "finish_reason": {"type": "stop"},
                        },
                    }
                ]
                * 4,
            )

        with patch(
            "sieval.core.models.connection_factory.httpx.AsyncHTTPTransport",
            return_value=httpx.MockTransport(engine),
        ):
            model = SglangGenModel(model="m", api_base="http://e", api_key="k")
        model.pool._kv_admission_budget = budget

        await model.agenerate("hi", n=4, max_tokens=100)

        assert seen == [400]
        assert budget.borrowed_tokens == 0

    @pytest.mark.anyio
    async def test_a_pending_budget_is_read_at_the_first_request_once(self) -> None:
        budget = TokenBudget(10_000, context=32768, headroom=0)
        reads: list[int] = []
        seen: list[int] = []

        async def resolve() -> TokenBudget:
            reads.append(1)
            return budget

        def engine(_: httpx.Request) -> httpx.Response:
            seen.append(budget.borrowed_tokens)
            return httpx.Response(
                200,
                json=[
                    {
                        "text": "o",
                        "meta_info": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "cached_tokens": 0,
                            "finish_reason": {"type": "stop"},
                        },
                    }
                ],
            )

        with patch(
            "sieval.core.models.connection_factory.httpx.AsyncHTTPTransport",
            return_value=httpx.MockTransport(engine),
        ):
            model = SglangGenModel(model="m", api_base="http://e", api_key="k")
        pending = PendingTokenBudget(resolve)
        model.pool._kv_admission_budget = pending
        # Bound, not read: planning sends no request.
        assert model.pool.token_budget is None
        assert reads == []

        async with anyio.create_task_group() as tg:
            for _ in range(3):
                tg.start_soon(lambda: model.agenerate("hi", max_tokens=100))

        assert reads == [1]
        # Every request reserved from the budget it resolved.
        assert len(seen) == 3 and all(0 < held <= 300 for held in seen)
        assert model.pool.token_budget is budget
        assert budget.borrowed_tokens == 0

    @pytest.mark.anyio
    async def test_a_pending_budget_that_fails_fails_every_request_reading_once(
        self,
    ) -> None:
        reads: list[int] = []

        async def resolve() -> TokenBudget:
            reads.append(1)
            await anyio.sleep(0)
            raise RuntimeError("no KV pool")

        pending = PendingTokenBudget(resolve)
        failed: list[str] = []

        async def request() -> None:
            try:
                await pending.resolve()
            except RuntimeError as exc:
                failed.append(str(exc))

        async with anyio.create_task_group() as tg:
            for _ in range(5):
                tg.start_soon(request)
        await request()

        assert failed == ["no KV pool"] * 6
        assert reads == [1]

    @pytest.mark.anyio
    async def test_a_pending_budget_closes_the_adaptive_one_it_resolved(
        self,
    ) -> None:
        probe = _Probe(None)

        async def resolve() -> TokenBudget:
            return _adaptive(probe)

        pending = PendingTokenBudget(resolve)
        await pending.aclose()  # never resolved: nothing to close
        assert probe.closed is False
        await pending.resolve()
        await pending.aclose()
        assert probe.closed is True


class _Probe:
    """Answers *loads* in turn, then the last one forever."""

    def __init__(self, *loads: EngineLoad | None) -> None:
        self.loads = list(loads)
        self.calls = 0
        self.closed = False

    async def __call__(self) -> EngineLoad | None:
        self.calls += 1
        return self.loads.pop(0) if len(self.loads) > 1 else self.loads[0]

    async def aclose(self) -> None:
        self.closed = True


_BUSY = EngineLoad(waiting=2, token_usage=0.5)
_FREE = EngineLoad(waiting=0, token_usage=0.4)


def _adaptive(probe: _Probe, capacity: int = 100) -> AdaptiveTokenBudget:
    return AdaptiveTokenBudget(capacity, context=100, probe=probe, interval=0.01)


class TestAdaptive:
    @pytest.mark.anyio
    async def test_a_failed_probe_restores_static_admission(self):
        budget = _adaptive(_Raising(RuntimeError("unavailable")))
        budget._update(EngineLoad(1, 1.0))
        assert budget.total_tokens == 50
        for _ in range(3):
            await budget._observe()
        assert budget.total_tokens == 100
        await budget.aclose()

    @pytest.mark.anyio
    async def test_aclose_closes_the_probe(self) -> None:
        probe = _Probe(None)
        await _adaptive(probe).aclose()
        assert probe.closed

    @pytest.mark.parametrize(
        ("interval", "busy", "match"),
        [(0, 0.9, "interval"), (1, 0, "busy"), (1, 1.5, "busy")],
    )
    def test_bad_settings_are_refused(
        self, interval: float, busy: float, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            AdaptiveTokenBudget(
                1, context=1, probe=_Probe(None), interval=interval, busy=busy
            )


class _Raising(_Probe):
    def __init__(self, exc: Exception) -> None:
        super().__init__(None)
        self.exc = exc

    async def __call__(self) -> EngineLoad | None:
        raise self.exc


def _feedback(capacity: int = 100) -> AdaptiveTokenBudget:
    return AdaptiveTokenBudget(capacity, context=capacity, probe=_Probe(_FREE))


def test_isolated_full_pools_do_not_cut_the_budget():
    budget = _feedback(65536)
    for usage in (0.9533, 0.9587, 0.971, 0.9524, 0.9606):
        budget._update(EngineLoad(0, usage))
        assert budget.total_tokens == 65536
        budget._update(_FREE)


def test_sustained_kv_alone_leaves_headroom_once_and_recovers():
    budget = _feedback()
    hot = EngineLoad(0, 0.95)
    budget._update(hot)
    assert budget.total_tokens == 100
    for _ in range(6):
        budget._update(hot)
        assert budget.total_tokens == 90
    budget._update(_FREE)
    budget._update(EngineLoad(0, 0.9))
    budget._update(_FREE)
    assert budget.total_tokens == 90
    budget._update(_FREE)
    assert budget.total_tokens == 100


def test_queue_cuts_quickly_and_hot_readings_never_raise_a_cut_budget():
    budget = _feedback(65536)
    budget._update(_BUSY)
    assert budget.total_tokens == 65536
    budget._update(_BUSY)
    assert budget.total_tokens == 32768
    for _ in range(2):
        budget._update(EngineLoad(0, 0.99))
    assert budget.total_tokens == 32768
    budget._update(_FREE)
    assert budget.total_tokens == 32768
    budget._update(_FREE)
    assert budget.total_tokens == 39322
    for _ in range(8):
        budget._update(_FREE)
    assert budget.total_tokens == 65536
    budget._update(EngineLoad(1, 0.95))
    assert budget.total_tokens == 32768


@pytest.mark.anyio
async def test_prefill_queue_does_not_compound_cuts_while_the_wave_drains():
    budget = _feedback(65536)
    try:
        async with budget.reserve(64326):
            # A trace from 24 parallel-sampling requests: the scheduler
            # was filling the pool while 19 sequences waited for a slot.
            for waiting, usage in [
                (59, 0.229),
                (68, 0.385),
                (19, 0.474),
                (19, 0.579),
                (19, 0.737),
                (19, 0.856),
            ]:
                budget._update(EngineLoad(waiting, usage))
            assert budget.total_tokens == 58982
            assert budget.cuts == 1
            # No new admission can take place until the wave drains.
            for _ in range(4):
                budget._update(_BUSY)
            assert budget.total_tokens == 58982
        # The same stalled queue with room for new work still backs off.
        budget._update(_BUSY)
        budget._update(_BUSY)
        assert budget.total_tokens == 29491
        assert budget.cuts == 2
    finally:
        await budget.aclose()


@pytest.mark.anyio
async def test_hot_backlog_overrides_a_prefill_margin_immediately():
    budget = _feedback()
    try:
        async with budget.reserve(97):
            budget._update(EngineLoad(3, 0.3))
            budget._update(EngineLoad(4, 0.7))
            assert budget.total_tokens == 90
            budget._update(EngineLoad(1, 0.95))
            assert budget.total_tokens == 45
            assert budget.borrowed_tokens == 97
    finally:
        await budget.aclose()


def test_falling_usage_with_a_persistent_queue_still_halves_capacity():
    budget = _feedback()
    budget._update(EngineLoad(3, 0.8))
    budget._update(EngineLoad(3, 0.7))
    assert budget.total_tokens == 50


def test_missing_observations_break_streaks_and_restore_static():
    budget = _feedback()
    for signal in (EngineLoad(0, 0.97), _BUSY):
        budget._update(signal)
        budget._update(None)
        budget._update(signal)
        assert budget.total_tokens == 100
        budget._update(_FREE)
    budget._update(EngineLoad(1, 0.99))
    budget._update(_FREE)
    budget._update(None)
    budget._update(_FREE)
    assert budget.total_tokens == 50
    budget._update(None)
    budget._update(None)
    assert budget.total_tokens == 50
    budget._update(None)
    assert budget.total_tokens == 100


@pytest.mark.parametrize("capacity", [1, 2, 9, 11])
def test_tiny_budgets_keep_a_positive_limit(capacity):
    budget = _feedback(capacity)
    for _ in range(5):
        budget._update(EngineLoad(0, 1.0))
        assert 1 <= budget.total_tokens <= capacity
        budget._update(EngineLoad(1, 1.0))
    assert budget.total_tokens == 1
    for _ in range(2 * (capacity - 1)):
        budget._update(_FREE)
    assert budget.total_tokens == capacity


@pytest.mark.anyio
async def test_capacity_recovery_wakes_waiter_without_releasing_active_work():
    budget = _feedback()
    admitted = anyio.Event()

    async def request() -> None:
        async with budget.reserve(10):
            assert budget.borrowed_tokens == 100
            admitted.set()

    async with budget.reserve(90), anyio.create_task_group() as group:
        budget._update(EngineLoad(0, 0.98))
        budget._update(EngineLoad(0, 0.98))
        group.start_soon(request)
        await anyio.wait_all_tasks_blocked()
        assert not admitted.is_set()
        budget._update(_FREE)
        await anyio.wait_all_tasks_blocked()
        assert not admitted.is_set()
        budget._update(_FREE)
        with anyio.fail_after(1):
            await admitted.wait()
        assert budget.borrowed_tokens == 90
    assert budget.borrowed_tokens == 0
    await budget.aclose()


@pytest.mark.anyio
async def test_idle_sampler_does_not_carry_pressure_into_another_burst():
    budget = _feedback()
    async with budget.reserve(90):
        budget._update(EngineLoad(1, 0.99))
        budget._update(_BUSY)
        assert budget.total_tokens == 50
        assert budget.borrowed_tokens == 90
    assert budget._sampler is not None
    await budget._sampler
    async with budget.reserve(10):
        budget._update(_BUSY)
        assert budget.total_tokens == 100
    await budget.aclose()


@pytest.mark.anyio
async def test_feedback_observes_without_waiters_and_does_not_cancel_work():
    probe = _Probe(EngineLoad(0, 0.99))
    budget = AdaptiveTokenBudget(100, context=100, probe=probe, interval=0.005)
    async with budget.reserve(90):
        with anyio.fail_after(2):
            while budget.total_tokens == 100:
                await anyio.sleep(0.001)
        assert probe.calls >= 2
        assert budget.borrowed_tokens == 90
        assert budget.total_tokens == 90
        assert not budget._fits(1)
    await budget.aclose()
    assert probe.closed
    assert budget._sampler is None


@pytest.mark.parametrize("n", [1, 4, 8])
def test_auto_counts_each_sequence_with_the_final_limit(n):
    b = AdaptiveTokenBudget(8192, context=4096, headroom=256, probe=_Probe(_FREE))
    assert b.weight(n, 1080, prompt_tokens=3000) == 4080 * n
    assert b.weight(n, 2048, prompt_tokens=100) == 2148 * n
    assert b.weight(n, None, prompt_tokens=100) == 4096 * n
    assert b.weight(n, 2048) == 4096 * n
    assert b.fallbacks == 2


@pytest.mark.anyio
@pytest.mark.parametrize("n", [1, 4, 8])
@pytest.mark.parametrize("count", [9200, None])
async def test_native_auto_charges_rendered_prompt_without_changing_generation(
    n, count
):
    import json

    budget = AdaptiveTokenBudget(200000, context=32768, probe=_Probe(_FREE))
    requests = []

    def engine(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.path, budget.borrowed_tokens))
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            assert request.headers["authorization"] == "Bearer k"
            assert body["prompt"] == "long prompt"
            return httpx.Response(200, json={"count": count})
        assert body["sampling_params"]["max_new_tokens"] == 100
        reply = {
            "text": "o",
            "meta_info": {
                "prompt_tokens": 9200,
                "completion_tokens": 1,
                "cached_tokens": 0,
                "finish_reason": {"type": "stop"},
            },
        }
        return httpx.Response(200, json=[reply] * n if n > 1 else reply)

    with patch(
        "sieval.core.models.connection_factory.httpx.AsyncHTTPTransport",
        return_value=httpx.MockTransport(engine),
    ):
        model = SglangGenModel(model="m", api_base="http://e/v1", api_key="k")
    model.pool._kv_admission_budget = budget
    try:
        await model.agenerate("long prompt", n=n, max_tokens=100)
        assert requests == [
            ("/tokenize", 0),
            ("/generate", n * (9300 if count else 32768)),
        ]
        assert budget.borrowed_tokens == 0
    finally:
        await budget.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("sized", [True, False])
@pytest.mark.parametrize("count", [6000, None])
async def test_auto_counts_once_and_charges_the_final_limit(sized, count):
    from sieval.core.models.budget import WindowSizing
    from sieval.core.models.overflow import OverflowScope, overflow_scope
    from tests.unit.core.models.test_overflow import _chat, _chat_ok

    budget = AdaptiveTokenBudget(200000, context=8192, probe=_Probe(_FREE))
    charges = []
    model = _chat()
    model.pool._kv_admission_budget = budget
    scope = OverflowScope(model, sizing=WindowSizing(8192, 1000) if sized else None)

    async def engine(*_args, **_kwargs):
        charges.append(budget.borrowed_tokens)
        return _chat_ok()

    try:
        with (
            patch.object(
                type(model), "_count_prompt_tokens", return_value=count
            ) as measure,
            overflow_scope(scope),
            patch("httpx.AsyncHTTPTransport.handle_async_request", side_effect=engine),
        ):
            await model.agenerate("hi", max_tokens=1600)
            measure.assert_awaited_once()
        assert charges == [8192 if count is None else (7192 if sized else 7600)]
    finally:
        await budget.aclose()
