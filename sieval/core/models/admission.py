"""Admitting requests to an engine by the KV cache they may hold.

One ``n: 16`` request at 28672 tokens holds what 16 ``n: 1`` ones do, so a
request count does not bound an engine's KV cache. Past it, the engine
retracts running requests and queues the rest. :class:`KVAdmissionBudget` admits by
tokens instead, before the request is sent, so no client timeout runs while
it waits. :class:`AdaptiveKVAdmissionBudget` also holds requests back while the
engine reports it is congested. :class:`PendingKVAdmissionBudget` defers either to
the first request, for an engine not up when its root was bound.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

import asyncio
import contextvars
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

import anyio
from loguru import logger


def _at_least(name: str, value: int, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class KVAdmissionBudget:
    """A first-come-first-served gate over *capacity* KV tokens.

    A request reserves ``n * min(context, max_tokens + headroom)`` tokens
    (:meth:`weight`), a full *context* per sequence when ``max_tokens`` is
    unset. It is admitted when it fits beside what is held, or alone when it
    is larger than the whole capacity. Admission keeps arrival order, so small
    requests never starve a large one.
    """

    def __init__(self, capacity: int, *, context: int, headroom: int = 0) -> None:
        self._capacity = _at_least("capacity", capacity)
        self._context = _at_least("context", context)
        self._headroom = _at_least("headroom", headroom, minimum=0)
        self._held = 0
        self._waiters: deque[tuple[int, anyio.Event]] = deque()

    # ``borrowed_tokens`` / ``total_tokens``: read by a request record
    # (``request_log.LimiterLoad``).
    @property
    def borrowed_tokens(self) -> int:
        return self._held

    @property
    def total_tokens(self) -> int:
        return self._capacity

    def weight(
        self, n: int, max_tokens: int | None, *, prompt_tokens: int | None = None
    ) -> int:
        """Tokens a request of *n* sequences up to *max_tokens* reserves."""
        _at_least("n", n)
        if max_tokens is None:
            return n * self._context
        return n * min(self._context, max_tokens + self._headroom)

    def reserve(self, tokens: int) -> "_Reservation":
        """An async context manager holding *tokens* while inside."""
        return _Reservation(self, _at_least("tokens", tokens))

    def _fits(self, tokens: int) -> bool:
        return self._held == 0 or self._held + tokens <= self._capacity

    def _admit(self) -> None:
        while self._waiters and self._fits(self._waiters[0][0]):
            tokens, event = self._waiters.popleft()
            self._held += tokens
            event.set()

    async def _acquire(self, tokens: int) -> None:
        if not self._waiters and self._fits(tokens):
            self._held += tokens
            return
        entry = (tokens, anyio.Event())
        self._waiters.append(entry)
        try:
            await self._wait(entry[1])
        except BaseException:
            if entry[1].is_set():  # admitted as it was cancelled
                self._release(tokens)
            else:
                self._waiters.remove(entry)
                self._admit()
            raise

    async def _wait(self, admitted: anyio.Event) -> None:
        await admitted.wait()

    def _release(self, tokens: int) -> None:
        self._held -= tokens
        self._admit()


class _Reservation:
    def __init__(self, budget: KVAdmissionBudget, tokens: int) -> None:
        self._budget = budget
        self._tokens = tokens

    async def __aenter__(self) -> Self:
        await self._budget._acquire(self._tokens)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._budget._release(self._tokens)


@dataclass(frozen=True)
class EngineLoad:
    """Requests the engine holds waiting, and the share of its fullest KV
    pool in use."""

    waiting: int
    token_usage: float


class LoadProbe(Protocol):
    """Reads the engine's load; ``None`` when it does not answer."""

    async def __call__(self) -> EngineLoad | None: ...

    async def aclose(self) -> None: ...


class AdaptiveKVAdmissionBudget(KVAdmissionBudget):
    """A :class:`KVAdmissionBudget` that also waits while the engine is congested.

    All Auto roots sample while active. A separate root limiter may cap
    request count independently of this shared token ceiling.
    """

    def __init__(
        self,
        capacity: int,
        *,
        context: int,
        headroom: int = 0,
        probe: LoadProbe,
        interval: float = 1.0,
        busy: float = 0.95,
        shared_prefix_page_tokens: int | None = None,
    ) -> None:
        super().__init__(capacity, context=context, headroom=headroom)
        if not interval > 0:
            raise ValueError("interval must be > 0")
        if not 0 < busy <= 1:
            raise ValueError("busy must be in (0, 1]")
        self._probe = probe
        self._interval = interval
        self._busy = busy
        self._page = (
            _at_least("shared_prefix_page_tokens", shared_prefix_page_tokens)
            if shared_prefix_page_tokens is not None
            else None
        )
        self.count_slots = anyio.CapacityLimiter(8)
        self._static = capacity
        self._step = (capacity + 9) // 10
        self._hot = False
        self._queued_at: float | None = None
        self._healthy = self._missing = 0
        self._sampler: asyncio.Task[None] | None = None
        self.cuts = self.fallbacks = 0

    def weight(
        self, n: int, max_tokens: int | None, *, prompt_tokens: int | None = None
    ) -> int:
        """Reserve every continuation and allow partial intra-request reuse."""
        _at_least("n", n)
        if prompt_tokens is None or max_tokens is None:
            self.fallbacks += 1
            return n * self._context
        prompt = _at_least("prompt_tokens", prompt_tokens, minimum=0)
        full = n * min(self._context, prompt + max_tokens)
        if self._page is None or n == 1 or prompt + max_tokens > self._context:
            return full
        # SGLang prefills the common prompt before expanding parallel
        # samples. Only complete pages before the last input token can
        # be shared. Keep the tail and every output private. Never take
        # credit across requests, even if the inputs happen to match.
        shared = (max(0, prompt - 1) // self._page) * self._page
        return full - (n - 1) * shared

    async def _acquire(self, tokens: int) -> None:
        if self._sampler is None or self._sampler.done():
            # An idle engine starts a new sampling period. Carrying a cut
            # across short bursts could leave no time for recovery.
            self._capacity = self._static
            self._hot = False
            self._queued_at = None
            self._healthy = self._missing = 0
            # The root outlives individual samples. Never retain the first
            # caller's request log or count probes as model attempts.
            self._sampler = asyncio.get_running_loop().create_task(
                self._sample(), context=contextvars.Context()
            )
        await super()._acquire(tokens)

    async def _sample(self) -> None:
        while self._held or self._waiters:
            await anyio.sleep(self._interval)
            if self._held or self._waiters:
                await self._observe()

    def _leave_margin(self) -> None:
        self._capacity = min(self._capacity, max(1, self._static - self._step))

    def _update(self, load: EngineLoad | None) -> None:
        """Distinguish useful KV occupancy from an engine backlog."""
        previous = self._capacity
        if load is None:
            self._hot = False
            self._queued_at = None
            self._healthy = 0
            self._missing += 1
            if self._missing >= 3:
                self._capacity = self._static
        else:
            self._missing = 0
            hot = load.token_usage >= self._busy
            prior = self._queued_at
            self._queued_at = load.token_usage if load.waiting else None
            if load.waiting and (hot or prior is not None):
                # Parallel prefill can grow the queue while filling an
                # otherwise idle pool. Leave a margin during that growth.
                # A hot queue still warrants immediate backoff.
                if not hot and prior is not None and load.token_usage > prior:
                    self._leave_margin()
                elif hot or self._held <= self._capacity:
                    # Cutting again while earlier reservations still exceed
                    # the reduced limit cannot drain them any faster.
                    self._capacity = max(1, self._capacity // 2)
                self._healthy = 0
                self._queued_at = None
            elif hot:
                if self._hot:
                    self._leave_margin()
                self._healthy = 0
            elif load.waiting or load.token_usage >= self._busy * 0.9:
                self._healthy = 0
            else:
                self._healthy += 1
                if self._healthy >= 2:
                    self._capacity = min(self._static, self._capacity + self._step)
                    self._healthy = 0
            self._hot = hot and not load.waiting
        if previous > self._capacity:
            self.cuts += 1
        if previous != self._capacity:
            logger.info(
                "KV admission {} -> {} tokens, load={}, missing={}",
                previous,
                self._capacity,
                load,
                self._missing,
            )
        self._admit()

    async def _observe(self) -> None:
        load = None
        try:
            with anyio.move_on_after(self._interval * 2):
                load = await self._probe()
        except Exception:  # telemetry failures cannot fail a generation
            load = None
        self._update(load)

    async def aclose(self) -> None:
        """Stop the sampler and report admission decisions for this root."""
        if self._sampler is not None:
            self._sampler.cancel()
            await asyncio.gather(self._sampler, return_exceptions=True)
            self._sampler = None
        logger.info(
            "KV admission: pool={}, final={}, reductions={}, full-window fallbacks={}",
            self._static,
            self._capacity,
            self.cuts,
            self.fallbacks,
        )
        await self._probe.aclose()


class PendingKVAdmissionBudget:
    """KV admission for an engine not up when the root was bound.

    *resolve* runs once, at the first request (the engine is up by then), and
    gives the budget, or ``None`` for no admission. A failed read is kept and
    raised to every later request, so a broken engine is not read per request.
    """

    def __init__(
        self, resolve: Callable[[], Awaitable[KVAdmissionBudget | None]]
    ) -> None:
        self._resolve = resolve
        self._lock = anyio.Lock()
        self._done = False
        self._budget: KVAdmissionBudget | None = None
        self._error: Exception | None = None

    @property
    def resolved(self) -> KVAdmissionBudget | None:
        """The budget once resolved; ``None`` before that or for none."""
        return self._budget

    async def resolve(self) -> KVAdmissionBudget | None:
        if not self._done:
            async with self._lock:
                if not self._done:
                    try:
                        self._budget = await self._resolve()
                    except Exception as exc:
                        self._error = exc
                    self._done = True
        if self._error is not None:
            # Reset: re-raising one instance would grow its traceback per request.
            raise self._error.with_traceback(None)
        return self._budget

    async def aclose(self) -> None:
        if isinstance(self._budget, AdaptiveKVAdmissionBudget):
            await self._budget.aclose()


# Compatibility imports for pre-policy callers.
TokenBudget = KVAdmissionBudget
AdaptiveTokenBudget = AdaptiveKVAdmissionBudget
PendingTokenBudget = PendingKVAdmissionBudget
