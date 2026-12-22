"""Unit tests for the full MMMLU k-shot base-model CLP task.

AI-Generated Code - GPT-5-Codex (OpenAI)
"""

from typing import cast

import pytest
from datasets import Dataset as HFDataset
from datasets import DatasetDict as HFDatasetDict

from sieval.core.models import Request, Response, TokenLogprob, TopKEntry
from sieval.core.models.gen_model import GenModel
from sieval.core.tasks import (
    JudgementRecord,
    PredictionRecord,
    PromptRecord,
    TaskContext,
    TaskStageOutput,
    build_judgement_record,
    build_prediction_record,
    build_rollout_judgement,
)
from sieval.core.tasks.metrics import interval_declaration_problems
from sieval.datasets.mmmlu import MMMLUDataset, MMMLUDatasetSample
from sieval.tasks.mmmlu_kshot_clp import (
    MMMLUKShotClpTask,
    OfficialScores,
)
from tests.conftest import HandlerTransport

_FinalCtx = TaskContext[
    MMMLUDatasetSample,
    PromptRecord,
    TaskStageOutput[OfficialScores],
    PredictionRecord,
    JudgementRecord,
]


class _TopLogprobGenModel(GenModel):
    def _build_default_transport(self) -> HandlerTransport:
        return HandlerTransport(self._stub_arun, "openai_completions")

    async def _stub_arun(self, req: Request) -> Response:
        if not (req.scoring.sampled_logprobs or req.scoring.input_scoring):
            return Response(texts=("",))
        return Response(
            texts=(" C",),
            finish_reasons=("length",),
            logprobs=(TokenLogprob(token=" C", logprob=-0.1),),
            top_logprobs=(
                (
                    TopKEntry(token=" A", logprob=-3.0),
                    TopKEntry(token=" B", logprob=-2.0),
                    TopKEntry(token=" C", logprob=-0.1),
                    TopKEntry(token=" D", logprob=-4.0),
                ),
            ),
        )


def _sample(
    index: int,
    *,
    locale: str = "zh_cn",
    locale_display_name: str = "Simplified Chinese",
    subject: str = "abstract_algebra",
    category: str = "stem",
    answer: str = "C",
) -> MMMLUDatasetSample:
    return {
        "Question": f"题目 {locale} {subject} {index}",
        "A": f"选项A{index}",
        "B": f"选项B{index}",
        "C": f"选项C{index}",
        "D": f"选项D{index}",
        "Answer": answer,
        "Subject": subject,
        "Category": category,
        "Locale": locale,
        "LocaleDisplayName": locale_display_name,
    }


def _dataset(samples: list[MMMLUDatasetSample]) -> MMMLUDataset:
    return MMMLUDataset(
        _hf_dict=HFDatasetDict(
            {"test": HFDataset.from_list([dict(s) for s in samples])}
        )
    )


def _task(
    samples: list[MMMLUDatasetSample], *, n_shot: int = 2, **kwargs
) -> MMMLUKShotClpTask:
    return MMMLUKShotClpTask(
        _dataset(samples),
        _TopLogprobGenModel(model="mock-gen", api_key="fake"),
        n_shot=n_shot,
        **kwargs,
    )


@pytest.mark.anyio
async def test_setup_reserves_fewshot_per_locale_subject_and_excludes_from_test():
    samples = [
        *[_sample(i, locale="zh_cn", subject="abstract_algebra") for i in range(3)],
        *[
            _sample(
                i,
                locale="de_de",
                locale_display_name="German",
                subject="business_ethics",
                category="other",
            )
            for i in range(3)
        ],
    ]
    task = _task(samples, n_shot=2)

    await task.setup()

    test_set = task.dataset.test_set
    assert test_set is not None
    assert [row["Question"] for row in test_set] == [
        "题目 zh_cn abstract_algebra 2",
        "题目 de_de business_ethics 2",
    ]


@pytest.mark.anyio
async def test_preprocess_uses_same_locale_subject_fewshot_examples():
    samples = [
        *[_sample(i, locale="zh_cn", subject="abstract_algebra") for i in range(3)],
        *[
            _sample(
                i,
                locale="de_de",
                locale_display_name="German",
                subject="abstract_algebra",
            )
            for i in range(3)
        ],
    ]
    task = _task(samples, n_shot=2)
    await task.setup()

    pre = await task.preprocess(
        _sample(2, locale="zh_cn", subject="abstract_algebra"),
        TaskContext(sample_id=0, raw_sample=_sample(2)),
    )
    # A record's `prompt` is JSONValue; this base-model task always builds a str.
    prompt = cast(str, pre["prompt"])

    assert prompt.startswith(
        "The following are multiple choice questions (with answers) about "
        "abstract algebra (Simplified Chinese).\n\n"
    )
    assert prompt.count("Answer: C") == 2
    assert "German" not in prompt
    assert prompt.endswith("D. 选项D2\nAnswer:")


@pytest.mark.anyio
async def test_infer_postprocess_and_feedback_use_top_logprobs():
    raw = _sample(2)
    task = _task([_sample(0), _sample(1), raw], n_shot=2)
    ctx = TaskContext(sample_id=2, raw_sample=raw)

    inferred = await task.infer({"prompt": "prompt"}, ctx)
    post = await task.postprocess(inferred, ctx)
    finalize, feedback = await task.feedback(
        post,
        TaskContext(sample_id=2, raw_sample=raw, infer_result=inferred),
    )

    assert isinstance(inferred, TaskStageOutput)
    assert post == build_prediction_record(["C"])
    assert finalize is True
    assert feedback["rollouts"][0]["correct"] is True
    assert feedback["reference"] == "C"
    assert feedback["extra"]["locale"] == "zh_cn"
    assert feedback["extra"]["category"] == "stem"
    # The per-option probabilities are mechanism detail, kept as one mapping.
    # They are softmaxed, not one-hot, so the discriminating check is that the
    # argmaxed option is the one carrying the largest probability mass.
    probs = feedback["rollouts"][0]["extra"]["probs"]
    assert set(probs) == {"A", "B", "C", "D"}
    assert max(probs, key=probs.__getitem__) == "C"


@pytest.mark.anyio
async def test_feedback_without_a_raw_sample_fails_the_sample():
    """No gold means no verdict, not a wrong-by-default one.

    Twin of the cmmlu case: DENOMINATOR_JUDGED, so failing keeps the sample out
    of the denominator rather than counting it wrong.
    """
    task = _task([_sample(i) for i in range(3)], n_shot=0)

    with pytest.raises(ValueError, match="no raw sample to grade against"):
        await task.feedback(
            build_prediction_record(["B"]),
            TaskContext(sample_id=3, raw_sample=None),
        )


@pytest.mark.anyio
async def test_report_returns_weighted_overall_locale_category_and_subject_scores():
    task = _task([_sample(i) for i in range(3)], n_shot=2)
    finals: list[_FinalCtx] = [
        TaskContext(
            sample_id=0,
            raw_sample=_sample(0, locale="zh_cn", subject="abstract_algebra"),
            feedback_result=build_judgement_record(
                "C",
                [
                    build_rollout_judgement(
                        0,
                        True,
                        extra={"probs": {"A": 0.0, "B": 0.0, "C": 1.0, "D": 0.0}},
                    )
                ],
                extra={
                    "subject": "abstract_algebra",
                    "category": "stem",
                    "locale": "zh_cn",
                },
            ),
        ),
        TaskContext(
            sample_id=1,
            raw_sample=_sample(1, locale="zh_cn", subject="abstract_algebra"),
            feedback_result=build_judgement_record(
                "C",
                [
                    build_rollout_judgement(
                        0,
                        False,
                        extra={"probs": {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}},
                    )
                ],
                extra={
                    "subject": "abstract_algebra",
                    "category": "stem",
                    "locale": "zh_cn",
                },
            ),
        ),
        TaskContext(
            sample_id=2,
            raw_sample=_sample(
                2,
                locale="de_de",
                locale_display_name="German",
                subject="business_ethics",
                category="other",
            ),
            feedback_result=build_judgement_record(
                "C",
                [
                    build_rollout_judgement(
                        0,
                        True,
                        extra={"probs": {"A": 0.0, "B": 0.0, "C": 1.0, "D": 0.0}},
                    )
                ],
                extra={
                    "subject": "business_ethics",
                    "category": "other",
                    "locale": "de_de",
                },
            ),
        ),
    ]
    fails: list[_FinalCtx] = [
        TaskContext(
            sample_id=3,
            raw_sample=_sample(
                3,
                locale="de_de",
                locale_display_name="German",
                subject="business_ethics",
                category="other",
            ),
        )
    ]

    report = await task.report(finals, fails)

    # The de_de fail (sample 3) is an infra failure: excluded from the
    # denominator and reported separately, so de_de scores 100.0 (1/1 final)
    # rather than 50.0 (1/2 with the fail counted wrong), and overall is 2/3.
    assert report["score"] == pytest.approx(200 / 3)
    assert report["score_mmmlu"] == pytest.approx(200 / 3)
    assert report["score_locale_zh_cn"] == 50.0
    assert report["score_locale_de_de"] == 100.0
    assert report["score_locale_zh_cn_category_stem"] == 50.0
    assert report["score_locale_de_de_category_other"] == 100.0
    assert report["score_locale_zh_cn_subject_abstract_algebra"] == 50.0
    assert report["score_locale_de_de_subject_business_ethics"] == 100.0
    assert report["fails"] == 1.0
    assert isinstance(report["fails"], float)
    assert "pass@1" not in report

    # JUDGED, like the headline: the de_de fail is outside the population, so 3
    # -- not the 4 samples the run asked for. The locale / category / subject
    # breakdowns are their own axes and get no population of their own.
    assert report["n_problems"] == 3
    interval = report["score_ci95"]
    assert isinstance(interval, list)
    lo, hi = interval
    # Bound and narrowed: this report's values are a `float | str | list[float]`
    # union, and `<` against the unnarrowed union is a type error.
    score = report["score"]
    assert isinstance(score, float)
    assert lo < score < hi
    # `score_mmmlu` is `score` under its own name, so it carries the same bounds.
    # The locale / category / subject breakdowns each remain uninterval'd: one
    # `n_problems` cannot say what any of them is clustered on.
    assert report["score_mmmlu_ci95"] == [lo, hi]
    assert report["ci95_units"] == {"score": "n_problems", "score_mmmlu": "n_problems"}
    assert "score_locale_zh_cn_ci95" not in report
    # The task tests call report() directly, so the runner's finalizer never sees
    # this dict -- run the validator here or a missing declaration ships.
    assert interval_declaration_problems(report) == []


@pytest.mark.anyio
async def test_test_split_fewshot_requires_held_out_examples_per_locale_subject():
    task = _task([_sample(0), _sample(1)], n_shot=2)

    with pytest.raises(ValueError, match="requires at least 3 test examples"):
        await task.setup()


# Subsampling used to be `sample_fraction`/`sample_seed`/`sample_by` on this task,
# applied by a hand-rolled sampler in `setup()`. It is now a dataset operation
# (`stratified_sample(by=[Locale, Subject], fraction=...)`), so its coverage lives
# with the transform in tests/unit/core/test_datasets.py::TestStratifiedFraction —
# including that the subsample stays deterministic across two identical calls.


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_shot": -1}, "n_shot must be >= 0"),
        ({"logprobs": 0}, "logprobs must be >= 1"),
    ],
)
def test_rejects_invalid_construction_args(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _task([_sample(0), _sample(1), _sample(2)], **kwargs)


@pytest.mark.anyio
async def test_demo_change_rechecks_request_after_setup(tmp_path, monkeypatch):
    from sieval.core.runners import TaskRunner
    from tests.conftest import make_config

    calls = []
    original = _TopLogprobGenModel._stub_arun

    async def send(model, req):
        calls.append(req)
        return await original(model, req)

    monkeypatch.setattr(_TopLogprobGenModel, "_stub_arun", send)
    for i, (demo, gold) in enumerate([("A", "C"), ("A", "B"), ("D", "B")]):
        task = _task([_sample(0, answer=demo), _sample(1, answer=gold)], n_shot=1)
        runner = TaskRunner(task, make_config(tmp_path, resume=bool(i)))
        report = await runner.arun()
        assert report["fails"] == 0
        assert report["score"] == (100.0 if i == 0 else 0.0)
        assert len(calls) == (1 if i < 2 else 2)
