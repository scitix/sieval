"""IMO-AnswerBench zero-shot generative task.

Non-strict *generative* port of Google DeepMind's IMO-Bench AnswerBench (upstream
is agentic — the agent submits its answer via an ``answer`` tool call; here the
model answers generatively and we extract the last ``\\boxed{}``). The OFFICIAL
grader is an LLM autograder (AnswerAutoGrader, Gemini 2.5 Pro); as a deterministic,
reproducible SUBSTITUTE we vendor EnvCommons's ``verify_math_answer`` (math_verify)
fed by a parsing-layer ``normalize_answer`` (symmetric ``$``-wrapping like the HMMT
sibling) so it handles commutativity / factoring / set-equality. This is a
deliberate, strictly-more-conservative deviation from the official grader — every
divergence is enumerated in ``reference_impl.notes`` below.

Dual-source lineage: the boxed prompt + last-``\\boxed{}`` extraction follow
eth-sri/matharena (``community/matharena.py``); the answer grader is EnvCommons's
deterministic re-impl of IMO-Bench (``community/imo_bench.py``).

Environment prerequisite: unlike its siblings, this task's vendored grader catches
its own exceptions and falls back to string equality, so a broken LaTeX backend
would depress the score silently rather than raise. ``_ensure_grader_healthy``
probes it once per run and fails the run instead; it needs the ``math`` dependency
group (``math-verify[antlr4-11-0]``) actually installed, not merely importable.

Infer prerequisites: olympiad reasoning traces are very long — set a large output
budget (``max_tokens`` ≈ 131072) and a generous client read-timeout (300s+). At
``max_tokens=65536`` ~22% of samples truncate mid-reasoning with no boxed answer
(scored wrong); the score is therefore budget-sensitive.

AI-Generated Code - Claude Opus 4.8 (Anthropic)
"""

import asyncio
from typing import override

from loguru import logger

from sieval.community.imo_bench import normalize_answer, verify_math_answer
from sieval.community.matharena import build_prompt, extract_answer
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
from sieval.datasets import IMOAnswerBenchDatasetSample

from ._math_verify import normalize_vote

# IMO-Bench AnswerBench is an agentic harness whose only instruction is
# "Please reason step by step." and which reads the final answer via a tool call.
# For a non-agentic generative run we keep that reasoning instruction and add a
# boxed answer format so the short answer is parseable, then extract the last box.
IMO_ANSWER_BENCH_INSTRUCTION = (
    "Please reason step by step. Put your final answer within \\boxed{}."
)

# One gold/prediction pair the grader must call equivalent, used to probe it once
# per run (`_ensure_grader_healthy`). `$`-wrapped exactly like a real grade so the
# probe walks the same path, and picked to NEED the LaTeX backend: math_verify
# calls it True, while the string fallback verify_math_answer degrades to calls it
# False. That gap is the whole signal.
GRADER_CANARY = (r"$\frac{1}{2}$", "$0.5$")


@sieval_task(
    name="imo_answer_bench_0shot_gen",
    display_name="IMO-AnswerBench (0-shot, generative)",
    description=(
        "IMO-Bench AnswerBench (Google DeepMind) — 400 short-answer olympiad problems."
    ),
    eval_mode=EvalMode.GEN,
    n_shot=0,
    tags=("english", "open-ended"),
    deps_group="math",
    model_type="chat",
    status="stable",
    reference_kind="value",
    reference_impl=ReferenceImpl(
        source="IMO-Bench AnswerBench (Google DeepMind, arXiv 2511.01846) + eth-sri/matharena",  # noqa: E501
        url="https://github.com/google-deepmind/superhuman/tree/96fa6c4cc3a9bb7450ee7b6773b659d3a030dace/imobench",  # noqa: E501
        notes=(
            "Non-strict GENERATIVE port of IMO-Bench AnswerBench (Google DeepMind). "
            "Authoritative source: google-deepmind/superhuman (imobench/) + "
            "imobench.github.io + arXiv 2511.01846. Deviations from upstream:\n"
            "1. Harness: upstream is agentic (answer via an `answer` tool call); this "
            "is generative — last-\\boxed{} extraction (matharena extractor).\n"
            "2. Prompt: upstream is the bare 'Please reason step by step.'; we append "
            "'Put your final answer within \\boxed{}.' + a blank-line separator.\n"
            "3. Data: official answerbench_v2.csv (v2, released 2026-02-12, pinned by "
            "commit + sha256), which fixed ambiguous statements / incorrect answers; "
            "the old answerbench.csv (v1) is deprecated and NOT used. Two v2 rows "
            "carry known upstream spreadsheet artifacts, kept VERBATIM (faithful to "
            "the checksummed official CSV): imo-bench-algebra-036 (gold corrupted to "
            "the Category 'Algebra') and imo-bench-geometry-004 (gold Excel-"
            "autoformatted to the date serial '45752'); both grade wrong for ~any "
            "model (score impact <=0.5%).\n"
            "4. Grader: a DELIBERATE deviation from official. The official "
            "AnswerBench grader is an LLM autograder (AnswerAutoGrader, Gemini "
            "2.5 Pro; arXiv 2511.01846 §2.3/§5.1) and the paper rejects "
            "symbolic/SymPy matching as too narrow; the official imobench/ ships "
            "DATA ONLY (no grader code). With no runnable official grader, we "
            "vendor EnvCommons/IMO-Bench@66b014f1's deterministic "
            "verify_math_answer (its OpenReward re-impl; the 'No LLM graders / "
            "math_verify' wording is EnvCommons's README, not the paper). A "
            "deterministic grader fits sieval's reproducibility contract (an LLM "
            "grader would not) and is strictly MORE conservative — it cannot "
            "grade prose / infinite-set / functional-family answers, so sieval "
            "UNDER-counts vs the official autograder (see 'Out of scope' below). "
            "verify_math_answer / parse_answer are behaviorally identical to the "
            "pinned EnvCommons source (imports made lazy per sieval discipline), "
            "unchanged pin->HEAD.\n"
            "Grading path: a parsing-layer normalize_answer reconstructs the clean "
            "answer an agent would submit, then math_verify (symmetric $-wrap, HMMT-"
            "aligned) does all equivalence — commutativity / factoring / set-equality; "
            "no bespoke matching.\n"
            "Number: DeepSeek-V4-Pro pass@1 on v2 = 317/400 = 79.25% (real sieval "
            "eval through this task's code path, max_tokens=131072, 0 truncation, 0 "
            "unrecovered failures — 15 transient scitix upstream stream errors were "
            "recovered via --resume; the 2 corrupted-gold rows above count wrong). "
            "Historical: a v1 offline re-grade gave 76.75% — kept for reference only, "
            "NOT code-path-reproducible and computed against the deprecated v1 golds.\n"
            "Out of scope (needs upstream's agentic answer-tool channel or an LLM "
            "judge, not parsing): prose answers ('all odd primes'), infinite sets, "
            "quantified functional families — a few genuinely-correct such answers "
            "stay ungraded. \\boxed{} conflates format-compliance with math ability; "
            "the fidelity fix is a function-calling submission channel reproducing "
            "upstream's answer tool. Infer prereqs: large max_tokens (~131072) + "
            "generous client read-timeout (300s+); the score is budget-sensitive."
        ),
    ),
)
class IMOAnswerBenchZeroShotGenTask(
    Task[
        IMOAnswerBenchDatasetSample,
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
    postprocess_from_inference = True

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
        # Probe-once state for `_ensure_grader_healthy`. The flag is read outside
        # the lock so the common path stays lock-free; the lock only keeps the
        # first concurrent burst from probing once per sample. The verdict is
        # cached as a MESSAGE rather than an exception instance: every later
        # sample must still fail, and re-raising one instance would grow its
        # `__traceback__` once per sample for the length of the run.
        self._grader_probed = False
        self._grader_probe_error: str | None = None
        self._grader_probe_lock = asyncio.Lock()

    async def _ensure_grader_healthy(self) -> None:
        """Fail loudly, once, if the grader cannot do LaTeX equivalence at all.

        `verify_math_answer` catches `Exception` **itself** and falls back to
        ``gold.strip().lower() == pred.strip().lower()``. That is upstream's
        behaviour and stays. The cost is that a broken LaTeX backend never
        raises: it silently regrades the run by string equality, scoring every
        expression answer wrong while `fails` stays 0. It is the one grader
        failure this family's `except TimeoutError` contract cannot catch,
        because the swallow sits BELOW the call site rather than at it -- the
        sibling tasks are safe only because `_math_verify.verify_answer` has no
        handler of its own and lets the error through.

        So probe instead of trusting: one grade whose verdict flips with the
        backend. Raising lands the sample in `fails` as
        ``exception::RuntimeError``, the same signal the rest of the family gets
        for free -- no new metric, no new machinery.

        Only a definite ``False`` fails. A probe that times out is inconclusive,
        not negative, so it warns and stops probing rather than turning a loaded
        box into a failed run.

        A definite negative fails EVERY sample, not just the one that happened to
        probe -- but the probe itself is paid once and the verdict cached, so a
        400-problem run does not buy 400 worker round trips (times `max_retries`,
        since ``exception::RuntimeError`` is retriable) to re-learn one answer.

        Only the *swallowed* failure needs this. `math_verify` missing outright
        raises ``ImportError`` from `verify_math_answer`'s own import line, above
        the fallback, so it propagates as ``exception::ImportError`` through the
        ordinary contract and never reaches the canary.
        """
        if not self._grader_probed:
            async with self._grader_probe_lock:
                if not self._grader_probed:
                    self._grader_probe_error = await self._probe_grader()
                    self._grader_probed = True
        if self._grader_probe_error is not None:
            raise RuntimeError(self._grader_probe_error)

    async def _probe_grader(self) -> str | None:
        """Grade the canary once; the message to fail on, or ``None`` if healthy."""
        try:
            healthy = await run_cpu_bound(
                verify_math_answer, *GRADER_CANARY, timeout=GRADE_TIMEOUT
            )
        except TimeoutError:
            logger.warning(
                "Grader self-check timed out after {}s; proceeding unprobed. "
                "A LaTeX backend that is merely slow still grades correctly.",
                GRADE_TIMEOUT,
            )
            return None
        if healthy:
            return None
        return (
            f"Grader self-check failed: verify_math_answer{GRADER_CANARY} "
            "returned False, so math_verify cannot parse LaTeX and every "
            "grade is falling back to string equality -- expression "
            "answers would score wrong with no other symptom. Check the "
            "`math` dependency group (math-verify[antlr4-11-0]==0.8.0)."
        )

    @override
    async def preprocess(self, raw, ctx):
        return build_prompt_record(
            [
                {
                    "role": "user",
                    "content": build_prompt(
                        IMO_ANSWER_BENCH_INSTRUCTION, raw["problem"]
                    ),
                },
            ],
            reference=raw["answer"],
        )

    @override
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"], n=self._n)

    @override
    async def postprocess(self, inf, ctx):
        # Extract the last \boxed{} (matharena extractor), then reconstruct the
        # clean answer an agent would submit (parsing layer) so math_verify can
        # judge equivalence. None => no boxed answer found.
        return build_prediction_record(
            [
                normalize_answer(extract_answer(choice, strict_parsing=False))
                for choice in inf.texts
            ]
        )

    @override
    async def feedback(self, post, ctx):
        # Before trusting any verdict: this task's grader swallows its own
        # errors, so the `except TimeoutError` below cannot see a broken one.
        await self._ensure_grader_healthy()
        rollouts = []
        ground_truth = ctx.raw_sample["answer"]
        gold = normalize_answer(ground_truth)
        for rollout in post["rollouts"]:
            pred = rollout.get("prediction")
            if pred is None or gold is None:
                rollouts.append(build_rollout_judgement(rollout["index"], False))
                continue
            try:
                # Verbatim upstream grader (math_verify); symmetric $-wrapping like
                # the HMMT sibling so full expressions parse, gold first. math_verify
                # handles commutativity / factoring / set-equality — no bespoke logic.
                # In a worker process, like every other math-verify grader: its
                # timeouts are signal-based and it raises off the main thread.
                correct = await run_cpu_bound(
                    verify_math_answer, f"${gold}$", f"${pred}$", timeout=GRADE_TIMEOUT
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
                #
                # UNLIKE the siblings, that only covers errors this call site can
                # SEE. `verify_math_answer` catches `Exception` itself
                # (community/imo_bench.py) and falls back to string equality, so
                # a broken LaTeX backend never reaches here --
                # `_ensure_grader_healthy` is what covers that half.
                logger.warning(
                    "Grading sample {} exceeded {}s and was scored wrong; the "
                    "prediction is likely a shape the grader cannot bound.",
                    ctx.sample_id,
                    GRADE_TIMEOUT,
                )
                correct = False
            rollouts.append(build_rollout_judgement(rollout["index"], correct))
        # `reference` is the raw dataset gold, not the normalized one: normalization
        # can return None (nothing left after stripping), and a None reference is
        # reserved for "the ground truth is a procedure". The normalized form is a
        # parsing-layer detail of *how* the comparison ran, so it goes in `extra` --
        # where a None also reads correctly, as "the gold did not normalize".
        return True, build_judgement_record(
            ground_truth, rollouts, extra={"normalized_reference": gold}
        )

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
