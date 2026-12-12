"""Buffered streams still cooperate with timers and cancellation.

AI-Generated Code - GPT-6 (OpenAI)
"""

import anyio
import pytest

from sieval.core.models.dialects._streaming import StreamSlice, closing_stream


@pytest.mark.anyio
async def test_cancel_at_checkpoint_closes_under_shield():
    closed = []

    class Stream:
        async def close(self):
            await anyio.sleep(0)
            closed.append(True)

    with anyio.CancelScope() as scope:
        async with closing_stream(Stream()):
            budget = StreamSlice()
            scope.cancel()
            await budget.check()
            budget.deadline = 0
            await budget.check()
            pytest.fail("cancelled stream kept consuming")
    assert closed == [True]
