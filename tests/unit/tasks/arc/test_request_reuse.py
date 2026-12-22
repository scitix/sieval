"""Exercise ARC's single-call CLP and conditional/unconditional PPL requests.

AI-Generated Code - GPT-6 (OpenAI)
"""

import pytest

from sieval.core.models import Response, TokenLogprob, TopKEntry
from sieval.core.runners import TaskRunner
from sieval.tasks import (
    ARCChallengeFewShotClpTask,
    ARCChallengeFewShotPplTask,
    ARCEasyFewShotClpTask,
    ARCEasyFewShotPplTask,
)
from tests.conftest import MockDataset, MockGenModel, make_config


class _Scorer(MockGenModel):
    def __init__(self):
        self.calls = 0
        super().__init__()

    async def _stub_arun(self, req):
        self.calls += 1
        if req.scoring.input_scoring:
            return await super()._stub_arun(req)
        return Response(
            texts=("A",),
            logprobs=(TokenLogprob(token="A", logprob=-0.1),),
            top_logprobs=(
                (
                    TopKEntry(token=" A", logprob=-0.1),
                    TopKEntry(token=" B", logprob=-3.0),
                ),
            ),
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("cls", "calls", "changed"),
    [
        (ARCEasyFewShotClpTask, 1, 1),
        (ARCChallengeFewShotClpTask, 1, 1),
        (ARCEasyFewShotPplTask, 4, 2),
        (ARCChallengeFewShotPplTask, 4, 2),
    ],
)
async def test_resume_checks_choices_beyond_the_recorded_prompt(
    tmp_path, cls, calls, changed
):
    def runner(answer, second="ice", **options):
        row = {
            "question": "Which is hotter?",
            "choices": ["fire", second],
            "answer": answer,
        }
        model = _Scorer()
        task = cls(MockDataset([row]), model, n_shot=0)
        return TaskRunner(task, make_config(tmp_path, **options)), model

    first, model = runner(0)
    assert (await first.arun())["score"] == 100
    assert model.calls == calls
    revised, model = runner(1, resume=True)
    assert (await revised.arun())["score"] == 0
    assert model.calls == 0
    # PPL constructs both calls per option inside infer, after preprocessing.
    updated, model = runner(1, second="snow", resume=True)
    assert (await updated.arun())["fails"] == 0
    assert model.calls == changed
