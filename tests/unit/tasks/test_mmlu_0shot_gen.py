"""Unit tests for the MMLU 0-shot generative task.

AI-Generated Code - Claude Opus 4.8 (Anthropic)
"""

import pytest
from datasets import Dataset as HFDataset
from datasets import DatasetDict as HFDatasetDict

from sieval.core.models import Request, Response
from sieval.core.models.chat_model import ChatModel
from sieval.core.runners import TaskRunner
from sieval.core.tasks import (
    TaskContext,
    build_judgement_record,
    build_prediction_record,
    build_rollout_judgement,
)
from sieval.datasets.mmlu import MMLUDataset, MMLUDatasetSample
from sieval.tasks.mmlu_0shot_gen import MMLUZeroShotGenTask
from tests.conftest import (
    HandlerTransport,
    MockCountingChatModel,
    MockDataset,
    make_config,
)


class _StubChatModel(ChatModel):
    def __init__(self):
        super().__init__(model="mock-chat", api_key="fake")

    def _build_default_transport(self) -> HandlerTransport:
        return HandlerTransport(self._stub_arun, "openai_chat")

    async def _stub_arun(self, req: Request) -> Response:
        return Response(texts=("Answer: A",))


def _sample(subject: str = "anatomy", answer: int = 0) -> MMLUDatasetSample:
    return {
        "question": "Q?",
        "subject": subject,
        "choices": ["a", "b", "c", "d"],
        "answer": answer,
    }


def _task() -> MMLUZeroShotGenTask:
    dataset = MMLUDataset(
        _hf_dict=HFDatasetDict({"test": HFDataset.from_list([dict(_sample())])})
    )
    return MMLUZeroShotGenTask(dataset, _StubChatModel())


def _fb(correct: bool, subject: str = "anatomy", category: str = "other"):
    return build_judgement_record(
        "A",
        [build_rollout_judgement(0, correct)],
        extra={"subject": subject, "category": category},
    )


@pytest.mark.anyio
async def test_feedback_derives_letter_from_answer_index():
    task = _task()
    ctx = TaskContext(sample_id=0, raw_sample=_sample(subject="astronomy", answer=2))
    finalize, fb = await task.feedback(build_prediction_record(["C"]), ctx)
    assert finalize is True
    assert fb["reference"] == "C" and fb["rollouts"][0]["correct"] is True
    assert fb["extra"]["subject"] == "astronomy"


@pytest.mark.anyio
async def test_report_excludes_fails_from_denominator():
    # 1 correct final + 1 pipeline failure → score 100.0 over the finalized set;
    # the fail is reported separately (matches main's mmlu_0shot_gen). A
    # len(finals)+len(fails) denominator would give 50.0.
    task = _task()
    report = await task.report(
        [TaskContext(sample_id=0, raw_sample=_sample(), feedback_result=_fb(True))],
        [TaskContext(sample_id=1, raw_sample=_sample("anatomy", 1))],
    )
    assert report["fails"] == 1
    assert report["score"] == 100.0  # 1/1; fails excluded from the denominator
    assert report["score_other"] == 100.0


@pytest.mark.anyio
async def test_corrected_choice_reuses_prediction_and_updates_score(tmp_path):
    async def score(answer, **options):
        model = MockCountingChatModel(default_answer="Answer: A")
        task = MMLUZeroShotGenTask(MockDataset([dict(_sample(answer=answer))]), model)
        report = await TaskRunner(task, make_config(tmp_path, **options)).arun()
        return report["score"], model.call_count

    assert await score(0) == (100, 1)
    assert await score(1, resume=True) == (0, 0)
    assert await score(1, resume=True) == (0, 0)
