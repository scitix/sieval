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


@pytest.mark.anyio
async def test_buffered_events_allow_other_tasks_to_progress(monkeypatch):
    from sieval.core.models.dialects import _streaming

    clock = [0.0]
    monkeypatch.setattr(_streaming, "monotonic", lambda: clock[0])
    progress = []

    async def judge():
        progress.append("judge")

    budget = StreamSlice()
    async with anyio.create_task_group() as group:
        group.start_soon(judge)
        await budget.check()
        assert not progress
        clock[0] = 1
        await budget.check()
        assert progress == ["judge"]
        assert budget.deadline > clock[0]
