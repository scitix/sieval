"""Unit tests for the AdvancedIF 0-shot generative task.

The upstream judge prompts are CC-BY-NC-4.0 and are never redistributed, so
``compose_judge_prompt`` is stubbed here; :mod:`tests.unit.community.test_advanced_if`
covers the real assembly against stand-in templates.

AI-Generated Code - Claude Opus 5 (Anthropic)
"""

import json

import pytest
from datasets import Dataset as HFDataset
from datasets import DatasetDict as HFDatasetDict

from sieval.community import advanced_if as community_advanced_if
from sieval.core.models import ModelOutput, Request, Response, UsageStats
from sieval.core.models.chat_model import ChatModel
from sieval.core.runners import TaskRunner
from sieval.core.tasks import (
    GRADER_OUTPUT_KEY,
    TaskContext,
    build_judgement_record,
    build_rollout_judgement,
    iter_grader_outputs,
)
from sieval.core.tasks.metrics import interval_declaration_problems
from sieval.datasets.advanced_if import AdvancedIFDataset, AdvancedIFDatasetSample
from sieval.tasks import advanced_if_0shot_gen
from sieval.tasks.advanced_if_0shot_gen import AdvancedIFZeroShotGenTask
from tests.conftest import HandlerTransport, MockDataset, make_config, prompt_of

COMPLEX = "complex_if_single_turn_v5"
STEERABILITY = "system_steerability_v2"


class _ScriptedChatModel(ChatModel):
    """ChatModel returning a fixed reply, recording the last prompt it saw."""

    def __init__(self, reply: str, model: str = "mock"):
        super().__init__(model=model, api_key="fake")
        self._reply = reply
        self.last_prompt: str | None = None

    def _build_default_transport(self) -> HandlerTransport:
        return HandlerTransport(self._stub_arun, "openai_chat")

    async def _stub_arun(self, req: Request) -> Response:
        self.last_prompt = prompt_of(req)
        return Response(
            texts=(self._reply,) * req.sampling.n,
            usage=UsageStats(input_tokens=40, output_tokens=3, total_tokens=43),
        )


def _sample(
    benchmark_name: str = COMPLEX,
    rubrics: tuple[str, ...] = ("Is it two paragraphs?", "Are there two metaphors?"),
) -> AdvancedIFDatasetSample:
    return {
        "conversation_history": json.dumps(
            [
                {"role": "user", "content": "Write a story."},
                {"role": "assistant", "content": "Once upon a time."},
                {"role": "user", "content": "Now make it rhyme."},
            ]
        ),
        "benchmark_name": benchmark_name,
        "prompt_metadata": json.dumps({"rubrics": list(rubrics)}),
    }


def _judge_reply(checks: dict, satisfied: str) -> str:
    return json.dumps(
        {"rubrics_check": checks, "SATISFIED_ALL_REQUIREMENTS": satisfied}
    )


def _task(answer: str = "A rhyming story.", grader_reply: str = "{}"):
    sample = _sample()
    dataset = AdvancedIFDataset(
        _hf_dict=HFDatasetDict({"test": HFDataset.from_list([dict(sample)])})
    )
    model = _ScriptedChatModel(reply=answer, model="candidate")
    grader = _ScriptedChatModel(reply=grader_reply, model="o3-mini")
    return AdvancedIFZeroShotGenTask(dataset, model, grader=grader), grader


async def _run_to_feedback(task, sample):
    """Drive preprocess -> infer -> postprocess -> feedback for one sample."""
    ctx = TaskContext(sample_id=0, raw_sample=sample)
    pre = await task.preprocess(sample, ctx)
    ctx = TaskContext(sample_id=0, raw_sample=sample, preprocess_result=pre)
    inferred = await task.infer(pre, ctx)
    post = await task.postprocess(inferred, ctx)
    return await task.feedback(post, ctx)


@pytest.fixture(autouse=True)
def stub_upstream_prompts(monkeypatch):
    """Stand in for the non-redistributable judge prompts and their assembly.

    ``load_judge_prompts`` is stubbed as well as the assembly because
    construction validates the checkout, which no test machine has staged.
    """
    monkeypatch.setattr(
        advanced_if_0shot_gen,
        "compose_judge_prompt",
        lambda benchmark_name, messages, response, rubrics: (
            f"JUDGE[{benchmark_name}] resp={response} rubrics={len(rubrics)}"
        ),
    )
    monkeypatch.setattr(advanced_if_0shot_gen, "load_judge_prompts", lambda: None)


# --- grader is mandatory; rubric grading is the only scorer AdvancedIF has ---


def test_build_grader_requires_config():
    with pytest.raises(ValueError, match="requires an LLM grader"):
        AdvancedIFZeroShotGenTask._build_grader(None)


def test_construction_fails_without_the_upstream_checkout(monkeypatch):
    """The prompts are validated at construction, not at the first grade.

    Left to ``feedback``, a missing or drifted checkout costs a whole generation
    pass to discover: every grade raises, every sample fails, and the run still
    reports 0.0 -- a floor that reads as a score. The real loader runs here, so
    the check cannot be satisfied by a stub that never touches the environment.
    """
    monkeypatch.setattr(
        advanced_if_0shot_gen,
        "load_judge_prompts",
        community_advanced_if.load_judge_prompts,
    )
    monkeypatch.delenv("SIEVAL_ADVANCED_IF_SRC", raising=False)
    community_advanced_if.load_judge_prompts.cache_clear()

    with pytest.raises(RuntimeError, match="SIEVAL_ADVANCED_IF_SRC"):
        _task()


def test_build_grader_accepts_mapping_and_model():
    built = AdvancedIFZeroShotGenTask._build_grader(
        {"model": "o3-mini", "api_key": "fake"}
    )
    assert isinstance(built, ChatModel)
    existing = _ScriptedChatModel(reply="{}")
    assert AdvancedIFZeroShotGenTask._build_grader(existing) is existing


def test_constructor_accepts_composed_grader_model():
    base, grader = _task()
    task = AdvancedIFZeroShotGenTask(
        base.dataset,
        base.model,
        models_by_role={"grader": grader},
    )
    assert task._grader is grader


def test_constructor_rejects_missing_composed_grader_role():
    base, _ = _task()
    with pytest.raises(ValueError, match="missing the 'grader'"):
        AdvancedIFZeroShotGenTask(base.dataset, base.model, models_by_role={})


def test_constructor_rejects_ambiguous_grader_sources():
    base, grader = _task()
    with pytest.raises(ValueError, match="cannot both be supplied"):
        AdvancedIFZeroShotGenTask(
            base.dataset,
            base.model,
            grader=grader,
            models_by_role={"grader": grader},
        )


# --- preprocess ---


@pytest.mark.anyio
async def test_preprocess_sends_the_conversation_as_messages():
    task, _ = _task()
    sample = _sample()
    record = await task.preprocess(sample, TaskContext(sample_id=0, raw_sample=sample))
    assert record["prompt"] == [
        {"role": "user", "content": "Write a story."},
        {"role": "assistant", "content": "Once upon a time."},
        {"role": "user", "content": "Now make it rhyme."},
    ]


@pytest.mark.anyio
async def test_preprocess_omits_reference_and_carries_the_rubric():
    """The ground truth is a rubric -- a procedure, not a value to compare."""
    task, _ = _task()
    sample = _sample()
    record = await task.preprocess(sample, TaskContext(sample_id=0, raw_sample=sample))
    assert "reference" not in record
    assert record["extra"]["benchmark_name"] == COMPLEX
    assert record["extra"]["rubrics"] == [
        "Is it two paragraphs?",
        "Are there two metaphors?",
    ]


# --- postprocess ---


@pytest.mark.anyio
async def test_postprocess_normalizes_a_blank_response_to_none():
    task, _ = _task(answer="   ")
    ctx = TaskContext(sample_id=0)
    inferred = ModelOutput(model=task.model.meta(), texts=["   "])
    record = await task.postprocess(inferred, ctx)
    assert record["rollouts"][0].get("prediction") is None
    assert record["rollouts"][0]["extracted"] is False


# --- feedback ---


@pytest.mark.anyio
async def test_feedback_scores_a_fully_satisfied_response():
    task, grader = _task(
        grader_reply=_judge_reply({"question_1": "Yes", "question_2": "Yes"}, "Yes")
    )
    ok, judgement = await _run_to_feedback(task, _sample())

    assert ok is True
    rollout = judgement["rollouts"][0]
    assert rollout["correct"] is True
    assert rollout["score"] == 1.0
    assert rollout["metrics"] == {
        "satisfied_all": True,
        "rubric_level_pass_rate": 1.0,
    }
    assert judgement["reference"] is None
    assert judgement["extra"] == {"benchmark_name": COMPLEX, "n_rubrics": 2}
    # The grader saw the composed judge prompt, not the raw conversation.
    assert grader.last_prompt.startswith(f"JUDGE[{COMPLEX}]")


@pytest.mark.anyio
async def test_feedback_records_partial_credit_and_raw_counts():
    task, _ = _task(
        grader_reply=_judge_reply({"question_1": "Yes", "question_2": "No"}, "No")
    )
    _, judgement = await _run_to_feedback(task, _sample())

    rollout = judgement["rollouts"][0]
    assert rollout["correct"] is False
    assert rollout["score"] == 0.5
    # Raw counts, because a per-sample rate cannot reconstruct a pooled one.
    assert rollout["extra"]["n_checks"] == 2
    assert rollout["extra"]["n_checks_passed"] == 1
    assert rollout["extra"]["grader_parsed"] is True
    assert rollout["extra"]["rubrics_check"] == {
        "question_1": "Yes",
        "question_2": "No",
    }


@pytest.mark.anyio
async def test_feedback_persists_the_whole_grader_output():
    task, _ = _task(grader_reply=_judge_reply({"question_1": "Yes"}, "No"))
    _, judgement = await _run_to_feedback(task, _sample())

    grader_output = judgement["rollouts"][0]["extra"][GRADER_OUTPUT_KEY]
    assert grader_output["texts"] == [_judge_reply({"question_1": "Yes"}, "No")]
    assert grader_output["usage"]["total_tokens"] == 43


@pytest.mark.anyio
async def test_grader_spend_reaches_the_profiler():
    """One batched grader call per rollout, stored as a mapping.

    The whole rubric goes to the judge in a single indexed call -- upstream's
    shape, and one call rather than one per criterion -- so the rollout records a
    mapping and the profiler sees exactly one grader output for it.
    """
    task, _ = _task(grader_reply=_judge_reply({"question_1": "Yes"}, "Yes"))
    _, judgement = await _run_to_feedback(task, _sample())

    outputs = iter_grader_outputs(judgement)
    assert len(outputs) == 1
    assert outputs[0]["usage"]["total_tokens"] == 43


@pytest.mark.anyio
async def test_feedback_treats_an_unparseable_reply_as_a_failed_row():
    """Upstream's failed-row path: no pass, and no rubrics into the micro rate."""
    task, _ = _task(grader_reply="the judge rambled without emitting JSON")
    _, judgement = await _run_to_feedback(task, _sample())

    rollout = judgement["rollouts"][0]
    assert rollout["correct"] is False
    assert rollout["score"] == 0.0
    assert rollout["extra"]["grader_parsed"] is False
    assert rollout["extra"]["n_checks"] == 0
    assert rollout["extra"]["n_checks_passed"] == 0
    # The reply is still on disk -- the only evidence of what the grader did.
    assert rollout["extra"][GRADER_OUTPUT_KEY]["texts"] == [
        "the judge rambled without emitting JSON"
    ]


# --- report ---


def _final(
    benchmark_name: str,
    satisfied: bool,
    n_checks: int,
    n_passed: int,
    grader_parsed: bool = True,
):
    rate = n_passed / n_checks if n_checks else 0.0
    judgement = build_judgement_record(
        None,
        [
            build_rollout_judgement(
                0,
                satisfied,
                score=rate,
                metrics={"satisfied_all": satisfied, "rubric_level_pass_rate": rate},
                extra={
                    "n_checks": n_checks,
                    "n_checks_passed": n_passed,
                    "grader_parsed": grader_parsed,
                },
            )
        ],
        extra={"benchmark_name": benchmark_name, "n_rubrics": n_checks},
    )
    return TaskContext(sample_id=0, feedback_result=judgement)


@pytest.mark.anyio
async def test_report_pools_both_published_rates():
    task, _ = _task()
    finals = [
        _final(COMPLEX, True, 4, 4),
        _final(COMPLEX, False, 4, 2),
    ]
    report = await task.report(finals, [])

    assert report["score"] == pytest.approx(50.0)
    assert report["overall_pass_rate"] == pytest.approx(50.0)
    assert report["micro_pass_rate"] == pytest.approx(75.0)
    assert report["macro_pass_rate"] == pytest.approx(75.0)
    assert report["n_graded"] == 2.0
    assert report["n_rubric_checks"] == 8.0
    assert report["n_grader_unparsed"] == 0.0
    assert report["fails"] == 0

    # The interval rides `overall_pass_rate`, pooled over the 2 rollout units --
    # not `micro_pass_rate`, which pools over the 8 rubric checks. `n_problems`
    # counts PROBLEMS, so it must not equal `n_rubric_checks`; at n=1 it happens
    # to equal the rollout count too (see the n=2 case below, where it does not).
    assert report["n_problems"] == 2
    assert report["n_problems"] != report["n_rubric_checks"]
    interval = report["score_ci95"]
    assert isinstance(interval, list)
    lo, hi = interval
    score = report["score"]
    assert isinstance(score, float)
    assert lo < score < hi
    # `overall_pass_rate` is `score` under its own name, so it repeats the
    # headline bounds; `macro_pass_rate` is the per-rollout rubric mean and gets
    # its own. The two read 50.0 and 75.0 here, so a macro bound copied from the
    # headline fails to contain its own number.
    assert report["overall_pass_rate_ci95"] == [lo, hi]
    macro_interval = report["macro_pass_rate_ci95"]
    assert isinstance(macro_interval, list)
    assert macro_interval != interval
    assert macro_interval[0] < report["macro_pass_rate"] < macro_interval[1]
    assert report["ci95_units"] == {
        "score": "n_problems",
        "overall_pass_rate": "n_problems",
        "macro_pass_rate": "n_problems",
    }
    # `micro_pass_rate` pools over RUBRIC CHECKS and gets none, and neither do the
    # per-aspect breakdown keys.
    assert "micro_pass_rate_ci95" not in report
    assert f"{COMPLEX}_pass_rate_ci95" not in report
    # The task tests call report() directly, so the runner's finalizer never sees
    # this dict -- run the validator here or a missing declaration ships.
    assert interval_declaration_problems(report) == []


@pytest.mark.anyio
async def test_report_counts_failed_rollouts_in_the_interval_population():
    """A fail contributes `n` deterministic zeros to the denominator.

    Two samples at n=1 plus one fail: 2 graded + 1 stand-in = 3, so the interval
    is quoted over 3 rather than the 2 that were graded.
    """
    task, _ = _task()
    report = await task.report(
        [_final(COMPLEX, True, 2, 2), _final(COMPLEX, False, 2, 0)],
        [TaskContext(sample_id=9)],
    )

    assert report["overall_pass_rate"] == pytest.approx(100 / 3)
    assert report["n_problems"] == 3


@pytest.mark.anyio
async def test_report_n_problems_counts_problems_not_rollouts():
    """At n=2 the two counts diverge, and `n_problems` must be the smaller one.

    The headline is pooled over ROLLOUTS, so the denominator is 2 problems x 2
    rollouts = 4. `n_problems` is the field a reader sizes the evidence by, and
    reporting 4 there would overstate it two-fold and make the number
    uncomparable against a task that reports questions.
    """
    sample = _sample()
    dataset = AdvancedIFDataset(
        _hf_dict=HFDatasetDict({"test": HFDataset.from_list([dict(sample)])})
    )
    task = AdvancedIFZeroShotGenTask(
        dataset,
        _ScriptedChatModel(reply="x", model="candidate"),
        grader=_ScriptedChatModel(reply="{}", model="o3-mini"),
        n=2,
    )

    def _two_rollout_final(sample_id: int, *, passed: tuple[bool, bool]):
        return TaskContext(
            sample_id=sample_id,
            feedback_result=build_judgement_record(
                None,
                [
                    build_rollout_judgement(
                        i,
                        ok,
                        score=1.0 if ok else 0.0,
                        metrics={
                            "satisfied_all": ok,
                            "rubric_level_pass_rate": 1.0 if ok else 0.0,
                        },
                        extra={
                            "n_checks": 1,
                            "n_checks_passed": 1 if ok else 0,
                            "grader_parsed": True,
                        },
                    )
                    for i, ok in enumerate(passed)
                ],
                extra={"benchmark_name": COMPLEX},
            ),
        )

    report = await task.report(
        [
            _two_rollout_final(0, passed=(True, True)),
            _two_rollout_final(1, passed=(False, False)),
        ],
        [],
    )

    # 2 of 4 rollouts passed: the headline is over rollouts.
    assert report["overall_pass_rate"] == pytest.approx(50.0)
    assert report["n_graded"] == 4.0
    # ...but the population is 2 PROBLEMS, not the 4 rollouts.
    assert report["n_problems"] == 2
    interval = report["score_ci95"]
    assert isinstance(interval, list)
    lo, hi = interval
    assert lo < 50.0 < hi


@pytest.mark.anyio
async def test_report_macro_rate_reaches_the_report():
    """The per-rollout rubric rate is pooled, not left in the shard data.

    Equal rubric counts make micro == macro, so the two are separated with
    samples of different widths.
    """
    task, _ = _task()
    report = await task.report(
        [_final(COMPLEX, True, 1, 1), _final(COMPLEX, False, 9, 1)], []
    )

    assert report["micro_pass_rate"] == pytest.approx(20.0)
    assert report["macro_pass_rate"] == pytest.approx((1.0 + 1 / 9) / 2 * 100)


@pytest.mark.anyio
async def test_report_breaks_down_by_aspect():
    task, _ = _task()
    finals = [
        _final(COMPLEX, True, 2, 2),
        _final(STEERABILITY, False, 2, 1),
        _final(STEERABILITY, False, 2, 0),
    ]
    report = await task.report(finals, [])

    assert report[f"{COMPLEX}_pass_rate"] == pytest.approx(100.0)
    assert report[f"{COMPLEX}_n_graded"] == 1.0
    assert report[f"{STEERABILITY}_pass_rate"] == pytest.approx(0.0)
    assert report[f"{STEERABILITY}_micro_pass_rate"] == pytest.approx(25.0)
    assert report[f"{STEERABILITY}_macro_pass_rate"] == pytest.approx(25.0)
    assert report[f"{STEERABILITY}_n_graded"] == 2.0


@pytest.mark.anyio
async def test_report_separates_a_broken_grader_from_a_failing_model():
    """Two runs with identical rates, one of them graded by a broken grader.

    Every rate scores an unparseable reply exactly as it scores a response that
    missed every rubric, so no pass rate tells the two apart -- overall or per
    aspect, and a grader tends to break format on the long rows first.
    """
    task, _ = _task()
    failing_model = await task.report(
        [_final(COMPLEX, False, 2, 0), _final(STEERABILITY, False, 2, 0)], []
    )
    broken_grader = await task.report(
        [
            _final(COMPLEX, False, 0, 0, grader_parsed=False),
            _final(STEERABILITY, False, 0, 0, grader_parsed=False),
        ],
        [],
    )

    assert failing_model["score"] == broken_grader["score"] == 0.0
    assert failing_model["macro_pass_rate"] == broken_grader["macro_pass_rate"] == 0.0
    assert failing_model["micro_pass_rate"] == broken_grader["micro_pass_rate"] == 0.0
    assert failing_model["n_grader_unparsed"] == 0.0
    assert broken_grader["n_grader_unparsed"] == 2.0
    assert broken_grader[f"{COMPLEX}_n_grader_unparsed"] == 1.0
    assert broken_grader[f"{STEERABILITY}_n_grader_unparsed"] == 1.0


@pytest.mark.anyio
async def test_report_counts_pipeline_failures_as_non_passes():
    """A sample that never produced an answer still spans the requested set."""
    task, _ = _task()
    finals = [_final(COMPLEX, True, 2, 2)]
    report = await task.report(finals, [TaskContext(sample_id=1)])

    assert report["overall_pass_rate"] == pytest.approx(50.0)
    # A failure contributes no rubrics, so the micro rate is unaffected.
    assert report["micro_pass_rate"] == pytest.approx(100.0)
    # The macro rate does see it, as a 0.0 sample.
    assert report["macro_pass_rate"] == pytest.approx(50.0)
    assert report["n_graded"] == 1.0
    assert report["fails"] == 1
    # A sample that never reached the grader is not a grader-parse failure.
    assert report["n_grader_unparsed"] == 0.0
    # It has no aspect to attribute to, so the breakdown covers graded rollouts.
    assert report[f"{COMPLEX}_n_graded"] == 1.0


@pytest.mark.anyio
async def test_a_context_overflow_is_judged_as_the_blank_answer_it_is():
    """What the runner hands this task for a prompt the window could not hold.

    The empty output finishes ``context_overflow``; the grader is still asked,
    as for any blank answer, and its failed rubrics make the sample wrong.
    """
    from sieval.core.models.overflow import OverflowScope, overflow_scope

    sample = _sample()
    task, grader = _task(grader_reply=_judge_reply({"r1": "NO", "r2": "NO"}, "NO"))
    with overflow_scope(OverflowScope(task.model, convert=True, replay="too long")):
        ctx = TaskContext(sample_id=0, raw_sample=sample)
        pre = await task.preprocess(sample, ctx)
        ctx = TaskContext(sample_id=0, raw_sample=sample, preprocess_result=pre)
        inferred = await task.infer(pre, ctx)
    assert inferred.finish_reasons == ["context_overflow"]
    post = await task.postprocess(inferred, ctx)
    assert post["rollouts"][0]["extracted"] is False
    _, judgement = await task.feedback(post, ctx)
    assert judgement["n_correct"] == 0
    assert judgement["rollouts"][0]["score"] == 0.0
    assert grader.last_prompt is not None and "resp= rubrics" in grader.last_prompt


@pytest.mark.anyio
async def test_resume_rubric_changes_only_the_judge_request(tmp_path):
    def runner(rubrics, verdict, **options):
        model = _ScriptedChatModel(reply="A rhyming story.", model="candidate")
        grader = _ScriptedChatModel(
            reply=_judge_reply({"question_1": verdict}, verdict), model="o3-mini"
        )
        rows = MockDataset([dict(_sample(rubrics=rubrics))])
        task = AdvancedIFZeroShotGenTask(rows, model, grader=grader)
        return TaskRunner(task, make_config(tmp_path, **options)), model, grader

    initial, model, judge = runner(("Does it rhyme?",), "Yes")
    assert (await initial.arun())["score"] == 100
    assert model.last_prompt and judge.last_prompt.endswith("rubrics=1")

    updated, model, judge = runner(
        ("Does it rhyme?", "Is it a haiku?"), "No", resume=True
    )
    assert (await updated.arun())["score"] == 0
    assert model.last_prompt is None
    assert judge.last_prompt.endswith("rubrics=2")
