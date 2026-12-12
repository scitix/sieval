"""Bound uninterrupted consumption of already-buffered provider events.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any

import anyio


class StreamSlice:
    """Pull one event at a time. A ready SDK iterator may never suspend."""

    def __init__(self) -> None:
        self.deadline = monotonic() + 0.00025

    async def check(self) -> None:
        if monotonic() >= self.deadline:
            await anyio.lowlevel.checkpoint()
            self.deadline = monotonic() + 0.00025


@asynccontextmanager
async def closing_stream(stream: Any) -> AsyncIterator[None]:
    """Cancellation in the consumer leaves the SDK suspended at yield."""
    try:
        yield
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            with anyio.move_on_after(5, shield=True):
                await close()
