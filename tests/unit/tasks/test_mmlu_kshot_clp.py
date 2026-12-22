"""Unit tests for the MMLU few-shot base-model clp task.

AI-Generated Code - Claude Opus 4.8 (Anthropic)
"""

import pytest
from datasets import Dataset as HFDataset
from datasets import DatasetDict as HFDatasetDict

from sieval.core.models import (
    CompletionInput,
    Request,
    Response,
    TokenLogprob,
    TopKEntry,
)
from sieval.core.models.gen_model import GenModel
from sieval.core.runners import TaskRunner
from sieval.core.tasks import (
    TaskContext,
    build_judgement_record,
    build_prediction_record,
    build_rollout_judgement,
)
from sieval.core.tasks.metrics import interval_declaration_problems
from sieval.datasets.mmlu import MMLUDataset, MMLUDatasetSample
from sieval.tasks.mmlu_kshot_clp import (
    CHOICES,
    MMLUFewShotCLPTask,
    _format_example,
    _format_subject,
)
from tests.conftest import HandlerTransport, make_config


class _ScriptedGenModel(GenModel):
    """Returns a top_logprobs distribution favouring ``winner``.

    ``drop`` omits a letter from the top-k to exercise the missing-option path.
    """

    def __init__(self, winner: str = "A", drop: str | None = None):
        self._winner = winner
        self._drop = drop
        self.prompts: list[str] = []
        self.call_count = 0
        super().__init__(model="mock-gen", api_key="fake")

    def _build_default_transport(self) -> HandlerTransport:
        return HandlerTransport(self._stub_arun, "openai_completions")

    async def _stub_arun(self, req: Request) -> Response:
        if not (req.scoring.sampled_logprobs or req.scoring.input_scoring):
            return Response(texts=("",))
        assert isinstance(req.input, CompletionInput)
        self.prompts.append(req.input.text)
        self.call_count += 1
        # clp reads the next-token distribution, no echo
        assert req.scoring.input_scoring is False
        dist = tuple(
            TopKEntry(
                token=f" {label}",
                logprob=-0.1 if label == self._winner else -5.0,
            )
            for label in CHOICES
            if label != self._drop
        )
        return Response(
            texts=("",),
            logprobs=(TokenLogprob(token=self._winner, logprob=-0.1),),
            top_logprobs=(dist,),
        )


def _sample(
    subject: str = "abstract_algebra",
    question: str = "Q?",
    answer: int = 0,
    choices: list[str] | None = None,
) -> MMLUDatasetSample:
    return {
        "question": question,
        "subject": subject,
        "choices": choices or ["c0", "c1", "c2", "c3"],
        "answer": answer,
    }


def _dataset(
    dev_rows: list[MMLUDatasetSample], test_rows: list[MMLUDatasetSample]
) -> MMLUDataset:
    return MMLUDataset(
        _hf_dict=HFDatasetDict(
            {
                "dev": HFDataset.from_list([dict(r) for r in dev_rows]),
                "test": HFDataset.from_list([dict(r) for r in test_rows]),
            }
        )
    )


# --- Prompt format pinning (must match hendrycks/test evaluate_flan.py) ---


def test_format_subject_matches_reference():
    assert _format_subject("abstract_algebra") == " abstract algebra"
    assert _format_subject("anatomy") == " anatomy"


def test_format_example_with_and_without_answer():
    sample = _sample(question="What?", answer=2, choices=["w", "x", "y", "z"])
    assert (
        _format_example(sample, include_answer=False)
        == "What?\nA. w\nB. x\nC. y\nD. z\nAnswer:"
    )
    assert (
        _format_example(sample, include_answer=True)
        == "What?\nA. w\nB. x\nC. y\nD. z\nAnswer: C\n\n"
    )


@pytest.mark.anyio
async def test_header_and_prompt_are_byte_exact():
    dev = [_sample("anatomy", "S?", 0)]
    test = _sample("anatomy", "TESTQ", 1)
    task = MMLUFewShotCLPTask(_dataset(dev, [test]), _ScriptedGenModel(), n_shot=1)
    await task.setup()

    pre = await task.preprocess(test, TaskContext(sample_id=0, raw_sample=test))
    assert pre["prompt"] == (
        "The following are multiple choice questions (with answers) about"
        " anatomy.\n\n"
        "S?\nA. c0\nB. c1\nC. c2\nD. c3\nAnswer: A\n\n"
        "TESTQ\nA. c0\nB. c1\nC. c2\nD. c3\nAnswer:"
    )


# --- Few-shot: first n_shot dev examples per subject, in order ---


@pytest.mark.anyio
async def test_fewshot_is_per_subject_fixed_order():
    dev_rows = [_sample("anatomy", f"a{i}", 0) for i in range(7)] + [
        _sample("astronomy", f"s{i}", 1) for i in range(7)
    ]
    task = MMLUFewShotCLPTask(
        _dataset(dev_rows, [_sample("anatomy", "t", 0)]),
        _ScriptedGenModel(),
        n_shot=5,
    )
    await task.setup()

    anatomy = task._select_examples("anatomy")
    astronomy = task._select_examples("astronomy")
    assert [s["question"] for s in anatomy] == ["a0", "a1", "a2", "a3", "a4"]
    assert [s["question"] for s in astronomy] == ["s0", "s1", "s2", "s3", "s4"]


@pytest.mark.anyio
async def test_preprocess_uses_only_matching_subject_shots():
    dev_rows = [_sample("anatomy", f"a{i}", 0) for i in range(5)] + [
        _sample("astronomy", f"s{i}", 1) for i in range(5)
    ]
    test = _sample("astronomy", "TESTQ", 2)
    task = MMLUFewShotCLPTask(_dataset(dev_rows, [test]), _ScriptedGenModel(), n_shot=5)
    await task.setup()

    pre = await task.preprocess(test, TaskContext(sample_id=0, raw_sample=test))
    assert " astronomy." in pre["prompt"] and "anatomy" not in pre["prompt"]
    assert pre["prompt"].count("\nAnswer:") == 6  # 5 shots + test
    assert pre["prompt"].rstrip().endswith("Answer:")


# --- Scoring: single echo=False call, argmax over top_logprobs ---


@pytest.mark.anyio
async def test_infer_issues_single_call_echo_false():
    test = _sample("anatomy", "Q", 0)
    model = _ScriptedGenModel(winner="C")
    ds = _dataset([_sample("anatomy", "d", 0)], [test])
    task = MMLUFewShotCLPTask(ds, model, n_shot=1)
    await task.setup()
    ctx = TaskContext(sample_id=0, raw_sample=test)

    pre = await task.preprocess(test, ctx)
    await task.infer(pre, ctx)
    assert model.call_count == 1  # ONE call, not 4


@pytest.mark.anyio
async def test_postprocess_argmax_and_missing_choice_raises():
    test = _sample("anatomy", "Q", 0)
    ds = _dataset([_sample("anatomy", "d", 0)], [test])
    ctx = TaskContext(sample_id=0, raw_sample=test)

    task = MMLUFewShotCLPTask(ds, _ScriptedGenModel(winner="C"), n_shot=1)
    await task.setup()
    pre = await task.preprocess(test, ctx)
    inf = await task.infer(pre, ctx)
    assert await task.postprocess(inf, ctx) == build_prediction_record(["C"])

    dropped = MMLUFewShotCLPTask(ds, _ScriptedGenModel(winner="A", drop="D"), n_shot=1)
    await dropped.setup()
    inf2 = await dropped.infer(await dropped.preprocess(test, ctx), ctx)
    with pytest.raises(RuntimeError, match="missing option token"):
        await dropped.postprocess(inf2, ctx)


# --- Feedback + micro report (sibling-consistent with mmlu_0shot_gen) ---


@pytest.mark.anyio
async def test_feedback_and_report_micro_with_categories():
    test = _sample("abstract_algebra", "Q", 2)  # gold "C"
    task = MMLUFewShotCLPTask(
        _dataset([_sample("abstract_algebra", "d", 0)], [test]),
        _ScriptedGenModel(winner="C"),
        n_shot=1,
    )
    await task.setup()
    ctx = TaskContext(sample_id=0, raw_sample=test)

    inf = await task.infer(await task.preprocess(test, ctx), ctx)
    post = await task.postprocess(inf, ctx)
    finalize, fb = await task.feedback(post, ctx)
    assert finalize is True
    assert fb["rollouts"][0]["correct"] is True
    assert fb["reference"] == "C" and post["rollouts"][0]["prediction"] == "C"
    assert fb["extra"]["subject"] == "abstract_algebra"
    assert fb["extra"]["category"] == "stem"

    report = await task.report(
        [TaskContext(sample_id=0, raw_sample=test, feedback_result=fb)], []
    )
    assert report["score"] == 100.0
    assert report["score_stem"] == 100.0
    assert report["fails"] == 0


@pytest.mark.anyio
async def test_feedback_marks_wrong_prediction():
    test = _sample("anatomy", "Q", 0)  # gold "A"
    task = MMLUFewShotCLPTask(
        _dataset([_sample("anatomy", "d", 0)], [test]),
        _ScriptedGenModel(winner="D"),
        n_shot=1,
    )
    await task.setup()
    ctx = TaskContext(sample_id=0, raw_sample=test)
    inf = await task.infer(await task.preprocess(test, ctx), ctx)
    post = await task.postprocess(inf, ctx)
    _, fb = await task.feedback(post, ctx)
    assert fb["rollouts"][0]["correct"] is False
    assert post["rollouts"][0]["prediction"] == "D"


@pytest.mark.anyio
async def test_report_excludes_fails_from_denominator():
    # CLP-family convention (cmmlu / mmmlu): 1 correct final + 1 pipeline failure
    # → score 100.0 over the finalized set; the fail is reported separately, not
    # scored wrong. A len(finals)+len(fails) denominator would give 50.0.
    good = _sample("anatomy", "Q", 0)  # gold "A"
    failed = _sample("anatomy", "Q2", 1)
    task = MMLUFewShotCLPTask(
        _dataset([_sample("anatomy", "d", 0)], [good]),
        _ScriptedGenModel(winner="A"),
        n_shot=1,
    )
    await task.setup()
    ctx = TaskContext(sample_id=0, raw_sample=good)
    inf = await task.infer(await task.preprocess(good, ctx), ctx)
    _, fb = await task.feedback(await task.postprocess(inf, ctx), ctx)
    assert fb["rollouts"][0]["correct"] is True

    report = await task.report(
        [TaskContext(sample_id=0, raw_sample=good, feedback_result=fb)],
        [TaskContext(sample_id=1, raw_sample=failed)],
    )
    assert report["fails"] == 1
    assert report["score"] == 100.0  # 1/1; a finals+fails denom would give 50.0
    assert report["score_other"] == 100.0  # only the final buckets; fail excluded


@pytest.mark.anyio
async def test_report_interval_is_quoted_over_the_judged_population():
    good = _sample("anatomy", "Q", 0)
    task = MMLUFewShotCLPTask(
        _dataset([_sample("anatomy", "d", 0)], [good]),
        _ScriptedGenModel(winner="A"),
        n_shot=1,
    )
    await task.setup()

    def _final(sample_id: int, *, correct: bool) -> TaskContext:
        return TaskContext(
            sample_id=sample_id,
            raw_sample=good,
            feedback_result=build_judgement_record(
                "A",
                [build_rollout_judgement(0, correct)],
                extra={"subject": "anatomy", "category": "stem"},
            ),
        )

    report = await task.report(
        [_final(0, correct=True), _final(1, correct=False)],
        [TaskContext(sample_id=2, raw_sample=good)],
    )

    assert report["score"] == 50.0
    # JUDGED: the fail is outside the population, so 2 -- not the 3 samples the
    # run asked for. The CLP family excludes fails from the denominator, and the
    # interval has to be quoted over the same population the headline is.
    assert report["n_problems"] == 2
    interval = report["score_ci95"]
    assert isinstance(interval, list)
    lo, hi = interval
    assert lo < report["score"] < hi
    # The per-category breakdown deliberately ships without a population of its
    # own, so nothing invites reading this `n_problems` as covering it.
    assert "score_stem" in report
    # Those `score_<category>` keys are exactly what a pattern-matching check
    # cannot tell from an interval key, so run the runner's own check here.
    assert interval_declaration_problems(report) == []


# --- Validation ---


def test_invalid_k_and_logprobs_rejected():
    ds = _dataset([_sample()], [_sample()])
    with pytest.raises(ValueError, match="n_shot must be >= 0"):
        MMLUFewShotCLPTask(ds, _ScriptedGenModel(), n_shot=-1)
    with pytest.raises(ValueError, match="logprobs must be >= 1"):
        MMLUFewShotCLPTask(ds, _ScriptedGenModel(), logprobs=0)


@pytest.mark.anyio
async def test_missing_fewshot_split_raises():
    ds = MMLUDataset(
        _hf_dict=HFDatasetDict({"test": HFDataset.from_list([dict(_sample())])})
    )
    task = MMLUFewShotCLPTask(ds, _ScriptedGenModel(), n_shot=5)
    with pytest.raises(ValueError, match="dev"):
        await task.setup()


@pytest.mark.anyio
async def test_setup_raises_when_subject_has_too_few_dev_exemplars():
    # 1 anatomy dev row against n_shot=5: a bare slice would render 1 shot while
    # meta.json records n_shot=5. Aborts at setup(), not per sample.
    # Near-unreachable upstream: MMLU dev is a uniform 5/subject, so it can only
    # fire for n_shot > 5.
    task = MMLUFewShotCLPTask(
        _dataset([_sample("anatomy", "a0", 0)], [_sample("anatomy", "t", 0)]),
        _ScriptedGenModel(),
        n_shot=5,
    )
    with pytest.raises(ValueError, match=r"has 1 'dev' exemplars; need n_shot=5"):
        await task.setup()


@pytest.mark.anyio
async def test_preprocess_raises_for_subject_absent_from_dev():
    # A test subject with no dev rows at all is invisible to setup()'s sweep over
    # the dev pool, so it can only surface per sample. Still loud: 0 rendered
    # shots would otherwise pass silently against a recorded n_shot=5.
    dev = [_sample("anatomy", f"a{i}", 0) for i in range(5)]
    test = _sample("astronomy", "t", 0)
    task = MMLUFewShotCLPTask(_dataset(dev, [test]), _ScriptedGenModel(), n_shot=5)
    await task.setup()

    with pytest.raises(ValueError, match=r"has 0 'dev' exemplars; need n_shot=5"):
        await task.preprocess(test, TaskContext(sample_id=0, raw_sample=test))


@pytest.mark.anyio
async def test_replay_top_logprobs_on_a_corrected_label(tmp_path):
    async def score(sample, **config):
        model = _ScriptedGenModel()
        task = MMLUFewShotCLPTask(_dataset([], [sample]), model, n_shot=0)
        report = await TaskRunner(task, make_config(tmp_path, **config)).arun()
        return report["score"], model.call_count

    assert await score(_sample()) == (100, 1)
    assert await score(_sample(answer=1), resume=True) == (0, 0)
    assert await score(_sample(question="Changed?"), resume=True) == (100, 1)
