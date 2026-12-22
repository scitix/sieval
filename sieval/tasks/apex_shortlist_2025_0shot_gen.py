"""MathArena Apex Shortlist 2025 zero-shot generative task.

AI-Generated Code - Claude Opus 5 (1M context) (Anthropic)
"""

from typing import override

from loguru import logger

from sieval.community.matharena import BOXED_INSTRUCTION, build_prompt, extract_answer
from sieval.core.models import ModelOutput
from sieval.core.tasks import (
    EvalMode,
    JudgementRecord,
    PredictionRecord,
    PromptRecord,
    ReferenceImpl,
    Task,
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
    sampling_report,
    ungated_intervals,
)
from sieval.core.utils.offload import GRADE_TIMEOUT, run_cpu_bound
from sieval.datasets import ApexShortlist2025DatasetSample

from ._math_verify import normalize_vote, verify_answer


@sieval_task(
    name="apex_shortlist_2025_0shot_gen",
    display_name="MathArena Apex Shortlist 2025 (0-shot, generative)",
    description=(
        "MathArena Apex Shortlist 2025 — 47 problems where frontier models "
        "score around 50%."
    ),
    eval_mode=EvalMode.GEN,
    n_shot=0,
    tags=("english", "open-ended"),
    deps_group="math",
    model_type="chat",
    reference_kind="value",
    reference_impl=ReferenceImpl(
        source="matharena",
        url="https://github.com/eth-sri/matharena/blob/a11194deff8c67a232974a383795e8a2776b4c6f/configs/competitions/apex/shortlist_2025.yaml",
        notes=(
            "MathArena-aligned: boxed prompt, last-boxed extraction; equivalence "
            "via math-verify. REPEATS: upstream publishes at 4 runs/problem "
            "(`--n 4`); this task defaults to n=1, so pass n=4 as "
            "`tasks.<name>.args.n` to compare against matharena.ai — setting `n` on "
            "the model is overridden call-time, and k>n is rejected at construction. "
            "DEVIATION: golds are normalized by sieval.community.math.strip_string; "
            "matharena does not. SYMBOLIC GOLDS: problems 8, 12, 14 and 39 answer in "
            "a free variable (n-1, n(n-1)/2, 2n(n-1), 4N^3+9N^2+6N+1), so they lean "
            "on math-verify's symbolic equivalence where the rest of the set needs "
            "only numeric — and the non-strict last-integer fallback can never "
            "satisfy them (upstream is `strict_parsing: false` here too, so the "
            "fallback itself is parity). OVERLAP: 5 of the 47 duplicate sibling "
            "datasets, so a run covering them scores those twice — 29 = brumo_2025 "
            "problem 30 and 27/28 = hmmt_feb_2025 problems 19/20 byte-for-byte, plus "
            "25/26 = aime_2025 problems 14/15, which match only after normalization "
            "(same statement and gold; that loader mirrors opencompass/AIME2025, "
            "which re-typesets). Reconciled against every `source` string: the two it "
            "attributes to the HMMT 2025 team round are NOT duplicates, because "
            "hmmt_feb_2025 carries the individual rounds only. Not a superset of "
            "apex_2025 either — the two share no problem. PROMPT COHORT: this task "
            "sends the pinned config's `instruction`, which upstream later changed "
            "without re-running earlier rows — 30 of 42 models on matharena.ai's "
            "shortlist table (4,813/9,659 rollouts) match it; the rest carry a "
            "leading `Please reason step by step, and `. That confounds any delta "
            "against an older row rather than being a defect; measured once, on "
            "brumo_2025, at 0.8 pp — below that set's sampling noise. VALIDATED: "
            "replaying MathArena/apex_shortlist_outputs (9,659 rollouts) reproduces "
            "upstream's `correct` on 99.4%, inside the 96.2-99.7% band of the shipped "
            "AIME/HMMT ports; 43 of the 62 residual disagreements would close if "
            "sieval vendored upstream's normalize_string (it deliberately does not) — "
            "this set's expression-valued golds invite `X = <expr>` and prose-wrapped "
            "boxes, which the integer-answer AIME/HMMT sets almost never produce."
        ),
    ),
)
class ApexShortlist2025ZeroShotGenTask(
    Task[
        ApexShortlist2025DatasetSample,
        PromptRecord,
        ModelOutput,
        PredictionRecord,
        JudgementRecord,
        # `float | str`: the report carries `score_key`, which names a column
        # rather than measuring one; `list[float]` carries an interval, and
        # `dict[str, str]` the `ci95_units` map naming each interval's unit.
        dict[str, float | str | list[float] | dict[str, str]],
    ],
):
    replay_infer = True
    legacy_chat_prompt = True

    def __init__(self, dataset, model, name: str | None = None, k: int = 1, n: int = 1):
        super().__init__(dataset=dataset, model=model, name=name)
        if k > n:
            raise ValueError(
                f"pass@{k} needs at least {k} sample(s) per problem, got n={n}. "
                "Raise the task arg `n` (tasks.<name>.args.n) to at least k — "
                "setting `n` on the model is silently overridden call-time."
            )
        self._k = k
        self._n = n

    @override
    async def preprocess(self, raw, ctx):
        return build_prompt_record(
            [
                {
                    "role": "user",
                    "content": build_prompt(BOXED_INSTRUCTION, raw["problem"]),
                },
            ],
            reference=raw["answer"],
        )

    @override
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"], n=self._n)

    @override
    async def postprocess(self, inf, ctx):
        # MathArena-aligned: last \boxed{}; non-strict -> fall back to last integer.
        # list_answer mirrors grader.py's `gold_answer_is_list`: a comma in the gold
        # switches extraction to join the boxes on the model's final line instead of
        # keeping only the last one.
        raw = ctx.raw_sample
        list_answer = raw is not None and "," in raw["answer"]
        return build_prediction_record(
            [
                extract_answer(choice, strict_parsing=False, list_answer=list_answer)
                for choice in inf.texts
            ]
        )

    @override
    async def feedback(self, post, ctx):
        rollouts = []
        ground_truth = ctx.raw_sample["answer"]
        for rollout in post["rollouts"]:
            pred = rollout.get("prediction")
            if pred is None:
                rollouts.append(build_rollout_judgement(rollout["index"], False))
                continue
            pred_with_env = f"${pred}$"
            ref_with_env = f"${ground_truth}$"
            try:
                correct = await run_cpu_bound(
                    verify_answer, ref_with_env, pred_with_env, timeout=GRADE_TIMEOUT
                )
            except TimeoutError:
                # A grade that could not be COMPUTED IN TIME is a wrong answer,
                # not a failed run: the contract the whole math family keeps, and
                # `report` counts fails in the denominator, so the accuracy is
                # the same either way. Every OTHER exception now propagates and
                # the sample lands in `fails` as `exception::<class>` -- a grader
                # that is broken rather than slow (a dead worker, an optional
                # dependency missing from the environment) must not read as a
                # model that answered wrongly.
                logger.warning(
                    "Grading sample {} exceeded {}s and was scored wrong; the "
                    "prediction is likely a shape the grader cannot bound.",
                    ctx.sample_id,
                    GRADE_TIMEOUT,
                )
                correct = False
            rollouts.append(build_rollout_judgement(rollout["index"], correct))
        return True, build_judgement_record(ground_truth, rollouts)

    @override
    async def report(self, finals, fails):
        total = len(finals) + len(fails)
        rolled = sampling_report(
            finals,
            n=self._n,
            k=self._k,
            denominator=total,
            normalize=normalize_vote,
            score_key="pass@1",
            grouping=self.problem_groups(finals),
        )
        # Read back out of the shared block, so `score` cannot drift from it.
        pass_at_1 = rolled["pass@1"]
        metrics: dict[str, float | str | list[float] | dict[str, str]] = {
            "score": pass_at_1,
            "fails": len(fails),
            "pass@1": pass_at_1,
            SCORE_KEY_FIELD: "pass@1",
            DENOMINATOR_FIELD: DENOMINATOR_REQUESTED,
        }
        # Outside the n>1 gate, because the metrics they bracket are: `pass@1`
        # is published at every budget, and so is the headline copied from it.
        metrics |= ungated_intervals(rolled, metrics=("score", "pass@1"))
        if self._n > 1:
            # At n=1 the rest only restates `pass@1`.
            metrics.update(rolled)
        # Outside the gate: extraction health is a fact about the parser, not
        # about the draw, and n=1 is where a stopped extractor hides longest.
        return metrics | health_metrics(finals)
