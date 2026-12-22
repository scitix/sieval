"""SimpleQA Verified — 0-shot generative, LLM-autorater graded.

Faithful generative port of SimpleQA Verified (Google DeepMind, Haas et al.,
2025, arXiv:2509.07968): the model answers a short factuality question, and a
separate **LLM autorater** grades the free-form answer against the gold as
CORRECT / INCORRECT / NOT_ATTEMPTED. The headline metric is the F1 (harmonic
mean of the overall correct-rate and the accuracy-given-attempted).

The grader is supplied via the ``grader`` task arg (a model-config dict, or a
pre-built Model, on its own ``api_base``/``api_key``); the official autorater is
gpt-4.1-2025-04-14. Unlike sieval's deterministic-grader tasks, correctness
depends on a real grader model whose version sieval cannot pin the way it pins a
Hub revision, so for reproducibility pin the grader model and set
``temperature: 0``; each sample's parsed grade and the grader's full model
output (reply, reasoning, usage, finish reason, model id) are persisted under
the judgement record's ``extra`` — see :meth:`feedback` for why the raw output
is kept whole.

AI-Generated Code - Claude Opus 4.8 (Anthropic)
"""

from collections.abc import Hashable, Mapping
from typing import override

from sieval.community.simpleqa_verified import (
    GRADER_TEMPLATE,
    aggregate_metrics,
    parse_grade,
)
from sieval.core.models import ChatModel, Model, ModelOutput
from sieval.core.tasks import (
    GRADER_OUTPUT_KEY,
    EvalMode,
    InputKind,
    JudgementRecord,
    PredictionRecord,
    PromptRecord,
    ReferenceImpl,
    RequirementContext,
    RolloutJudgement,
    Task,
    TaskModelRequirement,
    TaskRequirements,
    build_judgement_record,
    build_prediction_record,
    build_prompt_record,
    build_rollout_judgement,
    sieval_task,
)
from sieval.core.tasks.metrics import (
    DENOMINATOR_FIELD,
    DENOMINATOR_REQUESTED,
    SCORE_KEY_FIELD,
    health_metrics,
    merge_metrics,
    metric_interval,
    problem_population,
)
from sieval.core.types import JSONValue
from sieval.core.utils.serialization import obj_to_dict
from sieval.datasets import SimpleQAVerifiedDatasetSample


@sieval_task(
    name="simpleqa_verified_0shot_gen",
    display_name="SimpleQA Verified (0-shot, generative)",
    description="Short-form factuality; free-form answer graded by an LLM autorater.",
    eval_mode=EvalMode.GEN,
    n_shot=0,
    tags=("english", "factuality", "open-ended"),
    model_type="chat",
    status="stable",
    reference_kind="value",
    reference_impl=ReferenceImpl(
        source="simpleqa-verified",
        url="https://arxiv.org/abs/2509.07968",
        notes=(
            "Generative port of SimpleQA Verified (Google DeepMind, arXiv:"
            "2509.07968) — a 1,000-prompt curated subset of OpenAI SimpleQA. "
            "The autorater prompt is the paper's updated prompt (Appendix A); "
            "grade parsing (A/B/C -> CORRECT/INCORRECT/NOT_ATTEMPTED, default C) "
            "and the F1 aggregation mirror openai/simple-evals@5e623c2b "
            "simpleqa_eval.py. Headline metric = F1 (harmonic mean of overall-"
            "correct and correct-given-attempted; official Gemini 2.5 Pro = "
            "55.6). Grader is a REAL LLM (official autorater: gpt-4.1-2025-04-14) "
            "supplied via the `grader` task arg on its own api_base/api_key. "
            "REPRODUCIBILITY: unlike deterministic-grader tasks, scores depend "
            "on the grader endpoint's model version (not pinnable like a Hub "
            "revision) — pin the grader model + temperature=0; the per-sample "
            "parsed grade and the grader's full ModelOutput (grader_output: "
            "reply, reasoning, usage, finish_reasons, model id) are persisted "
            "under the judgement record's `extra` — the reply being the only "
            "evidence of a verdict a re-grade need not reproduce, and "
            "(parse_grade defaults to NOT_ATTEMPTED) the only way to tell format "
            "drift from a real abstention; finish_reasons separates a reasoning "
            "autorater that spent its budget thinking from an empty API "
            "response. "
            "VALIDATION: google/gemma-4-31B-it scored F1 9.95 (n=1000, grader "
            "openai/gpt-4.1 via OpenRouter), within the official 10.7±2.1 band. "
            "Official numbers (Gemini 2.5 Pro 55.6; the band above) are from the "
            "DeepMind SimpleQA Verified leaderboard: "
            "https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified"
        ),
    ),
)
class SimpleQAVerifiedZeroShotGenTask(
    Task[
        SimpleQAVerifiedDatasetSample,
        PromptRecord,
        ModelOutput,
        PredictionRecord,
        JudgementRecord,
        # `str`: the report carries `score_key`, which names a column rather than
        # measuring one. `list[float]` is a per-bucket interval, and
        # `dict[str, str]` the map naming the population each is clustered on.
        dict[str, float | str | list[float] | dict[str, str]],
    ]
):
    replay_infer = True
    legacy_chat_prompt = True
    postprocess_from_inference = True

    @classmethod
    @override
    def model_requirements_for(
        cls, context: RequirementContext
    ) -> tuple[TaskModelRequirement, ...]:
        candidate = super().model_requirements_for(context)
        grader = cls._bind_role_requirement(
            context,
            "grader",
            TaskRequirements(input=InputKind.CHAT),
        )
        return candidate + grader

    def __init__(
        self,
        dataset,
        model,
        name: str | None = None,
        grader: Mapping | Model | None = None,
        n: int = 1,
        models_by_role: Mapping[str, Model] | None = None,
    ):
        super().__init__(dataset=dataset, model=model, name=name)
        self._n = n
        self._grader = self._resolve_role_model(
            "grader",
            grader,
            models_by_role,
            build=self._build_grader,
        )

    @staticmethod
    def _build_grader(grader: Mapping | Model | None) -> Model:
        """Resolve the ``grader`` task arg into a Model.

        Accepts a pre-built Model (used by tests / advanced configs) or a
        model-config mapping (the YAML path, e.g.
        ``{model: gpt-4.1, api_base: ..., temperature: 0}``). Grading is
        mandatory — there is no deterministic fallback — so ``None`` raises.
        """
        if isinstance(grader, Model):
            return grader
        if isinstance(grader, Mapping):
            return ChatModel(**grader)
        raise ValueError(
            "SimpleQA Verified requires an LLM grader. Pass `grader:` in the "
            "task args — a model-config dict such as "
            "{model: gpt-4.1, api_base: ..., api_key: ..., temperature: 0}."
        )

    @override
    def judge_prompts(self) -> Mapping[str, JSONValue]:
        return {"grader": GRADER_TEMPLATE}

    @override
    async def preprocess(self, raw, ctx):
        return build_prompt_record(
            [{"role": "user", "content": raw["problem"]}],
            reference=raw["answer"],
        )

    @override
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"], n=self._n)

    @override
    async def postprocess(self, inf, ctx):
        # Free-form factuality answer: the response is the answer, no extraction.
        # A blank answer normalizes to None so `extracted` stays a real signal;
        # the grader still sees "" and will rate it NOT_ATTEMPTED.
        return build_prediction_record(
            [text if text.strip() else None for text in inf.texts]
        )

    @override
    async def feedback(self, post, ctx):
        """Grade every rollout with the autorater, recording its full output.

        The grader is a model, so its output is persisted the way any model
        output is: ``extra["grader_output"]`` is the grader's ``ModelOutput``
        flattened to a plain dict — reply text, reasoning, usage, finish reason,
        request params, model id, all of it. Nothing is hand-picked, so no field
        is silently dropped and a future ``ModelOutput`` field is captured for
        free. ``extra["grade"]`` is the parsed verdict on top of that raw output
        — task logic, not model output, which is why it is a separate key.

        Keeping the reply matters because grading is not artifact-reproducible: a
        grader model version is not pinnable like a Hub revision, so the reply is
        the only durable evidence of a verdict a re-grade need not reproduce. And
        ``parse_grade`` defaults a non-matching reply to NOT_ATTEMPTED, which the
        F1 weights very differently from an incorrect answer — the reply is what
        separates format drift from a real abstention. A reasoning autorater can
        spend its whole budget thinking and return empty text; ``finish_reasons``
        (in the same output) is what separates that from an empty API response.

        The flattening uses ``add_type=False`` on purpose: it keeps the grader
        output a plain dict, so the judgement record stays uniformly plain-dict
        rather than nesting a typed ``@sieval_record`` object.
        """
        raw = ctx.raw_sample
        question = raw["problem"]
        gold = raw["answer"]

        rollouts: list[RolloutJudgement] = []
        for rollout in post["rollouts"]:
            predicted = rollout.get("prediction") or ""
            prompt = GRADER_TEMPLATE.format(
                question=question,
                target=gold,
                predicted_answer=predicted,
            )
            out = await self._grader.agenerate(prompt)
            reply = out.texts[0] if out.texts else ""
            grade = parse_grade(reply)
            rollouts.append(
                build_rollout_judgement(
                    rollout["index"],
                    # Three-way grade collapses to the headline bool; `grade` below
                    # keeps the full verdict, and report() aggregates from that.
                    grade == "CORRECT",
                    extra={
                        "grade": grade,
                        GRADER_OUTPUT_KEY: obj_to_dict(out, add_type=False),
                    },
                )
            )
        return True, build_judgement_record(gold, rollouts)

    @override
    async def report(self, finals, fails):
        by_sample = [
            [r["extra"]["grade"] for r in (f.feedback_result or {}).get("rollouts", [])]
            for f in finals
        ]
        graded = [grade for sample in by_sample for grade in sample]
        # Pipeline failures (exhausted retries) never produced a gradeable
        # answer; count each failed sample's requested attempts as
        # NOT_ATTEMPTED so the F1 spans the full requested set — matching the
        # official full-set metric and the gen-task family (imo_answer_bench,
        # gsm8k), rather than only the successfully-graded subset.
        grades = graded + ["NOT_ATTEMPTED"] * (self._n * len(fails))
        m = aggregate_metrics(grades)
        # Always supplied, never left None: these three rates are averaged over
        # ROLLOUTS, so an absent grouping would publish the ROLLOUT count as
        # `n_problems`. Does not move the interval -- see `problem_population`.
        grouping = problem_population(
            self.problem_groups(finals), finals, n_problems=len(finals) + len(fails)
        )
        return (
            {
                "score": m["f1"] * 100,
                "f1": m["f1"] * 100,
                "accuracy_given_attempted": m["accuracy_given_attempted"] * 100,
                "correct": m["is_correct"] * 100,
                "incorrect": m["is_incorrect"] * 100,
                "not_attempted": m["is_not_attempted"] * 100,
                "n_graded": len(graded),
                "fails": len(fails),
                SCORE_KEY_FIELD: "f1",
                DENOMINATOR_FIELD: DENOMINATOR_REQUESTED,
                # `not_attempted` is the autorater's reading of the answer; a blank
                # response the autorater never saw a claim in lands there too, so the
                # rate alone cannot say whether the model hedged or returned nothing.
                # Deliberately only `health_metrics` and not the rest of the sampling
                # block: RFC #74 defers `pass@k` / `maj@k` for the LLM-judged family,
                # while this one measures extraction rather than the draw and is
                # outside that gate.
            }
            | health_metrics(finals)
            | merge_metrics(
                # Three real buckets, so three estimands: `parse_grade` returns any of
                # CORRECT / INCORRECT / NOT_ATTEMPTED, and no one of these rates is
                # another mirrored. Each is a mean over the same rollout population of
                # its own per-sample count, declared over problems.
                #
                # `f1` and `accuracy_given_attempted` get none. The first is a
                # harmonic mean of two set-level rates and the second a ratio of two
                # rollout sums whose per-problem attempted counts differ, so no
                # per-problem value averages to either -- an estimator that does not
                # fit the estimand would publish a plausible-looking wrong width.
                metric_interval(
                    "correct",
                    [
                        float(sum(g == "CORRECT" for g in sample))
                        for sample in by_sample
                    ],
                    denominator=len(grades),
                    group_keys=grouping.keys,
                    n_problems=grouping.n_problems,
                ),
                metric_interval(
                    "incorrect",
                    [
                        float(sum(g == "INCORRECT" for g in sample))
                        for sample in by_sample
                    ],
                    denominator=len(grades),
                    group_keys=grouping.keys,
                    n_problems=grouping.n_problems,
                ),
                metric_interval(
                    "not_attempted",
                    # The one bucket whose fail stand-ins are not zeros: a failed
                    # sample contributes `n` NOT_ATTEMPTED grades, so leaving those
                    # units out would centre the interval BELOW the rate printed
                    # beside it. They enter as their own units, each carrying its
                    # whole requested budget -- a deterministic value, which widens
                    # the estimate rather than narrowing it.
                    [
                        float(sum(g == "NOT_ATTEMPTED" for g in sample))
                        for sample in by_sample
                    ]
                    + [float(self._n)] * len(fails),
                    denominator=len(grades),
                    group_keys=[*grouping.keys, *self._failed_keys(fails)],
                    n_problems=grouping.n_problems,
                ),
            )
        )

    def _failed_keys(self, fails) -> list[Hashable]:
        """A grouping key per failed sample, in the judged samples' key space.

        Only `not_attempted` needs them, and it needs them not to collide with a
        judged sample's: on a repeated split the failed copies of one problem
        belong in that problem's group, and on an unrepeated one every sample is
        its own problem -- where `problem_population`'s positional keys are
        integers, so these are tagged tuples instead of a second range that would
        fuse each failure into an unrelated question.
        """
        grouped = self.problem_groups(fails)
        if grouped is not None:
            return grouped.keys
        return [("fail", index) for index in range(len(fails))]
