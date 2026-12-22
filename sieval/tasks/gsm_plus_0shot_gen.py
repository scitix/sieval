"""
GSM-Plus 0-shot generative task, aligned with the upstream GSM-Plus evaluation.

Port of GSM-Plus's zero-shot CoT (chat/instruct) path (pinned commit
``3474129e``, ``scripts/openai_model_inference.py`` with ``--prompt_type cot``):

* Prompt (``prompt_template.py::cot_prompt_map_func``): a system turn carrying
  the ``#### [value]`` output contract, then a user turn
  ``"Question:\\n{question}\\nAnswer:\\nLet's think step by step."``. The serving
  backend applies the model's own chat template.
* Gold answer: ``extract_gold_ans`` fed ``solution``, **not** ``answer`` —
  upstream's ``get_gsmplus`` puts ``item["solution"]`` in its ``answers`` list.
* Answer extraction dispatches on the row's ``perturbation_type``
  (``extract_ans.py::test_answer``): seven perturbations use
  ``extract_pred_ans``, while ``critical thinking`` uses
  ``extract_pred_ans_none``, because that perturbation deletes a quantity the
  question needs, making the gold the string ``"None"`` ("unanswerable").
* Scoring: ``normalize_final_answer`` then ``check_sympy_equivalence``. Both,
  and the extractors, are vendored in ``sieval.community.gsm_plus``.
* ``score`` is accuracy over the whole set; ``report`` adds a per-perturbation
  breakdown and ``score_wo_critical_thinking`` (upstream's ``gsmplus_wo_ncr``),
  the pair the paper leads with.

**Fidelity, measured.** Replaying upstream's own stored predictions for both
models it published on this path reproduces its persisted ``gold`` and ``pred``
on 10552/10552 items each, and its verdict on 10527/10552 (99.76%; overall 61.43
vs published 61.19) for ``results/gpt-3.5-turbo.json``, 10537/10552 (99.86%;
85.72 vs 85.58) for ``results/gpt4.json`` — the latter after mapping its v0
labels, where ``necessary constraint removal`` is ``critical thinking``, the
``ncr`` of ``gsmplus_wo_ncr``.

All 40 verdict diffs go one way — upstream ``False``, this port ``True`` — and
every one is a genuinely equal pair (``3/1`` vs ``3``, ``7/20`` vs ``0.35``). The
cause is upstream's environment, not its logic: it pins ``sympy==1.12`` with no
``antlr4-python3-runtime``, so ``parse_latex`` raised into
``check_sympy_equivalence``'s bare ``except:``, making its published table a
string-equality one. sieval's ``[math]`` extra pins that runtime, so the same
vendored code reaches its symbolic branch. 31 of the 40 land on
``integer-decimal-fraction conversion``, the perturbation whose whole purpose is
rewriting integers as decimals and fractions. Matching the published digits would
mean deliberately breaking ``parse_latex``, so the port stays faithful.

**What ``status="stable"`` does not claim: a published-magnitude match.** Only
``gpt-3.5-turbo`` and ``gpt4`` — 2 of upstream's 28 published rows — came from
this 0-shot chat path; the other 26 came from ``general_model_inference.py``, an
n-shot raw-completion path, so a 0-shot score is no defect against an 8-shot row.
What transfers is the **shape**: ``critical thinking`` is the lowest of the eight
cells in 26 of 26 published rows carrying all of them, and two live runs
reproduce it (``gemma-3-27b-it`` full 10552: 84.11 overall / 63.08 that cell,
rank 1/8; ``gpt-oss-120b`` testmini: 80.83 / 47.67, rank 1/8; Spearman rho +0.976
vs the GPT-4 row for both). Live text was also scored differentially against
upstream's unmodified ``extract_ans.py``: 13752/13752 on gold, pred and verdict.

**Trap: the ``critical thinking`` cell is format-gated** — upstream's design,
ported deliberately. ``extract_pred_ans_none`` scores any response with no
``####`` marker as ``"None"``, i.e. *correct*, so an empty response, a
``\\boxed{}`` answer or a plain-prose number all score correct there, while the
same text is graded normally on the other seven perturbations. Measured share of
that cell's credit *earned* by a refusal phrase rather than *granted* by the
missing marker: 80.9% on the gemma run, but 1.4% on gpt-oss-120b. Read the cell
together with ``n_unextracted`` — a right-looking shape does not establish that
it measured refusal.

**Consequence: the repro decoding below is valid for a non-reasoning model
only.** A reasoning model spends ``max_tokens=512`` on hidden reasoning and
returns empty content, which the gate scores *correct* on ``critical thinking``
and wrong everywhere else — inverting the benchmark exactly where the paper's
headline sits. Paired control, same model and same 400 items with only
``max_tokens`` differing: that cell is 92.00 and the *easiest* of the eight at
512 (rank 8/8, rho +0.000 vs GPT-4), 64.00 and the hardest at 4096, while all
seven numeric cells rise. Most models tested returned empty content at 512, so
this is the common case rather than a corner.

Other deviations from upstream (documented, not silent):

* Only ``--prompt_type cot`` is ported; ``pot`` / ``complex`` / ``contrastive`` /
  ``ltm`` / ``cot_sc`` are separate prompting techniques (the paper's Table 5).
* Single rollout — upstream's ``cot_sc`` majority-votes 5 samples at temperature
  0.7 (``test_answer(mv=5)``); the ported path is ``mv == 1``.
* Report keys use the dataset's "distraction insertion" spelling; upstream's
  ``results/*.json`` dumps say "distractor insertion".
* Upstream's GSM8K-vs-GSM-Plus confusion matrix and decay rate
  (``report_metrics.py``) need a paired GSM8K run, so they belong to cross-task
  analysis; the ``seed_*`` columns they need are preserved on every sample.

Repro decoding (model-layer assets — set via ``models:`` / ``infer_args``, not in
this code): greedy ``temperature=0``, ``top_p=1.0``, ``max_tokens=512``, no stop
sequences (``extract_ans.py::invoke_openai`` defaults for non-``pot`` prompts).

AI-Generated Code - Claude Opus 5 (Anthropic)
"""

from collections import defaultdict
from typing import override

from loguru import logger

from sieval.community.gsm_plus import (
    CRITICAL_THINKING,
    extract_gold_ans,
    extract_prediction,
    is_equivalent,
)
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
    ProblemGrouping,
    health_metrics,
    interval_metrics,
    merge_metrics,
    metric_interval,
)
from sieval.core.utils.offload import GRADE_TIMEOUT, run_cpu_bound
from sieval.datasets import GSMPlusDatasetSample

#: Report key carrying `score_wo_critical_thinking`'s population: the problems
#: outside the `critical thinking` split, plus the failures whose perturbation
#: could not be recovered (which that rate charges as wrong). The second
#: population of this report -- `n_problems` is the headline's -- and the unit the
#: co-headline's interval declares.
WO_CRITICAL_THINKING_COUNT_FIELD = "n_problems_wo_critical_thinking"

# Verbatim from prompt_template.py::cot_prompt_map_func, which returns
# (template, instruction) -> (user turn, system turn).
SYSTEM_INSTRUCTION = (
    "Your task is to solve a series of math word problems by providing the "
    "final answer. Use the format #### [value] to highlight your answer. For "
    "example, if the answer is 560, you should write #### 560. Make sure to "
    "carefully read and understand each problem before providing your answer."
)


def _user_turn(question: str) -> str:
    return f"Question:\n{question}\nAnswer:\nLet's think step by step."


def _metric_key(perturbation_type: str) -> str:
    """Slug a perturbation type into a report key.

    ``"integer-decimal-fraction conversion"`` ->
    ``"integer_decimal_fraction_conversion"``.
    """
    return perturbation_type.replace("-", "_").replace(" ", "_")


@sieval_task(
    name="gsm_plus_0shot_gen",
    display_name="GSM-Plus (0-shot, generative)",
    description="GSM-Plus 0-shot CoT eval, scored overall and per perturbation type.",
    eval_mode=EvalMode.GEN,
    n_shot=0,
    tags=("english", "math-word-problems", "open-ended", "robustness"),
    deps_group="math",
    model_type="chat",
    status="stable",
    reference_kind="value",
    reference_impl=ReferenceImpl(
        source="qtli/GSM-Plus",
        url=(
            "https://github.com/qtli/GSM-Plus/tree/3474129ec12fcd3e8ac08cb037aca1928efca98c/scripts"
        ),
        notes=(
            "Zero-shot CoT protocol (--prompt_type cot): system turn = the "
            '"#### [value]" instruction, user turn = "Question:\\n{question}\\n'
            "Answer:\\nLet's think step by step.\"; chat template applied by the "
            "serving backend. Gold from `solution` via extract_gold_ans; "
            "extraction dispatches on perturbation_type (extract_pred_ans_none "
            'for `critical thinking`, whose gold is the string "None"); '
            "normalize_final_answer + check_sympy_equivalence scoring, all "
            "vendored in sieval.community.gsm_plus. LICENSE: that file is "
            "CC-BY-SA-4.0, not the repo's Apache-2.0 -- upstream's code repo "
            "states none at the pinned commit, so the dataset's own CC-BY-SA-4.0 "
            "is applied to the scoring code accompanying it; share-alike "
            "attaches to that one file, not the rest of the tree (see its "
            "header). Grading is offloaded to a worker process under "
            "GRADE_TIMEOUT, as for every sympy-backed grader here. FIDELITY: "
            "replaying both published 0-shot rows reproduces upstream's gold and "
            "pred 10552/10552 each, and its verdict on 10527/10552 (99.76%, "
            "61.19 -> 61.43 overall) for gpt-3.5-turbo and 10537/10552 (99.86%, "
            "85.58 -> 85.72) for gpt4 (v0 labels mapped). All 40 diffs are "
            "genuinely-equal fraction/decimal pairs upstream scored wrong "
            "because it pins sympy without the ANTLR runtime parse_latex needs, "
            "so its bare `except:` fell back to string equality; the "
            "integer-decimal-fraction cell moves most (62.32 -> 63.84). "
            "MAGNITUDES ARE NOT COMPARABLE across models: only 2 of upstream's "
            "28 published rows came from this 0-shot chat path, the other 26 "
            "being n-shot raw completions via general_model_inference.py. The "
            "transferable anchor is the shape -- critical thinking is the lowest "
            "cell in 26 of 26 published rows, reproduced by two live runs "
            "(gemma-3-27b-it full 10552: 84.11 overall / 63.08 that cell; "
            "gpt-oss-120b testmini: 80.83 / 47.67; Spearman rho +0.976 vs the "
            "GPT-4 row for both). Live scoring differential vs upstream's "
            "unmodified extract_ans.py: 13752/13752 on gold, pred and verdict. "
            "NOTE the critical-thinking cell is format-gated -- "
            "extract_pred_ans_none scores any response with no '####' marker as "
            "correct, so an empty response scores correct there; 80.9% of that "
            "cell was refusal-earned on the gemma run but only 1.4% on "
            "gpt-oss-120b, so read it with n_unextracted. Single-rollout only "
            "(upstream's cot_sc majority-votes 5 samples at temperature 0.7). "
            "Upstream decoding: temperature 0, top_p 1, max_tokens 512, no stop "
            "-- valid for a NON-REASONING model only, since a reasoning model "
            "spends 512 on hidden reasoning and returns empty content, which the "
            "gate scores correct on critical thinking and wrong elsewhere "
            "(paired control, only max_tokens differing: that cell 92.00 at 512 "
            "vs 64.00 at 4096, rank 8/8 -> 1/8, all seven numeric cells rising)."
        ),
    ),
)
class GSMPlusZeroShotGenTask(
    Task[
        GSMPlusDatasetSample,
        PromptRecord,
        ModelOutput,
        PredictionRecord,
        JudgementRecord,
        # `float | str`: the report carries `score_key`, which names a column
        # rather than measuring one; `list[float]` carries an interval, and
        # `dict[str, str]` the `ci95_units` map naming each interval's unit.
        dict[str, float | str | list[float] | dict[str, str]],
    ]
):
    replay_infer = True
    legacy_chat_prompt = True

    @override
    async def preprocess(self, raw, ctx):
        return build_prompt_record(
            [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": _user_turn(raw["question"])},
            ],
            reference=extract_gold_ans(raw["solution"]),
            extra={"perturbation_type": raw["perturbation_type"]},
        )

    @override
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"])

    @override
    async def postprocess(self, inf, ctx):
        text = inf.texts[0] if inf.texts else ""
        prediction = extract_prediction(text, ctx.raw_sample["perturbation_type"])
        # `""` is upstream's "nothing extracted", `None` the protocol's spelling
        # of it. The string `"None"` survives untouched — on a `critical thinking`
        # row that is a real answer ("unanswerable"), not a failed extraction.
        return build_prediction_record([prediction or None])

    @override
    async def feedback(self, post, ctx):
        gold = extract_gold_ans(ctx.raw_sample["solution"])
        perturbation_type = ctx.raw_sample["perturbation_type"]
        # `.get`, not `[]`: a None `prediction` is dropped on write, so indexing
        # works fresh and raises KeyError on resume — and that case is routine
        # here, being every `critical thinking` row whose response carried no
        # refusal phrase (487 of 10552 on a real gemma-3-27b-it run). `or ""`
        # restores what upstream's `test_answer` compares against.
        prediction = post["rollouts"][0].get("prediction") or ""
        # Offloaded like every other sympy-backed grader here: `parse_latex` +
        # `simplify` costs 4 ms typical / 328 ms worst case over upstream's own
        # 10552-item dump, and `simplify` is reached with no bound of its own
        # (criterion 2 in `core/utils/offload.py`). Inline that is ~42 s of CPU
        # on the one event loop every runner in the session shares.
        try:
            correct = await run_cpu_bound(
                is_equivalent, gold, prediction, timeout=GRADE_TIMEOUT
            )
        except TimeoutError:
            # An ungradeable answer is a wrong answer, not a failed run — the
            # contract every sibling math grader keeps. Propagating would land
            # the sample in `fails`, which reads as infrastructure breakage.
            logger.warning(
                "Grading sample {} exceeded {}s and was scored wrong; the "
                "prediction is likely a shape `simplify` cannot bound.",
                ctx.sample_id,
                GRADE_TIMEOUT,
            )
            correct = False
        return True, build_judgement_record(
            gold,
            [build_rollout_judgement(0, bool(correct))],
            extra={"perturbation_type": perturbation_type},
        )

    @override
    async def report(self, finals, fails):
        # Accuracy over the full requested set (finals + fails), matching the
        # gsm8k/math-0shot-gen family and upstream's own denominator — every item
        # in the prediction file — so a pipeline failure counts as wrong.
        per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]
        correct_num = 0
        # The same per-sample verdicts `accuracy` is a mean of, kept as the axis
        # the interval is estimated on rather than recomputed below.
        first: list[float] = []
        # The subset `score_wo_critical_thinking` averages, and where each of its
        # members sits in `finals` -- so a repeat grouping can be restricted to
        # them positionally rather than re-derived.
        wo_first: list[float] = []
        wo_positions: list[int] = []
        for position, ctx in enumerate(finals):
            perturbation_type = ctx.feedback_result["extra"]["perturbation_type"]
            correct = ctx.feedback_result["rollouts"][0]["correct"]
            first.append(1.0 if correct else 0.0)
            if perturbation_type != CRITICAL_THINKING:
                wo_first.append(1.0 if correct else 0.0)
                wo_positions.append(position)
            if correct:
                correct_num += 1
                per_type[perturbation_type][0] += 1
            per_type[perturbation_type][1] += 1
        untyped_fails = 0
        for ctx in fails:
            # A fail scores 0 but still owes its perturbation a denominator slot,
            # and `raw_sample` is the only place its type survives — a fail never
            # reached feedback. One that died before the sample was attached has
            # no type, so it can only reach the type-free denominators.
            if ctx.raw_sample is not None:
                per_type[ctx.raw_sample["perturbation_type"]][1] += 1
            else:
                untyped_fails += 1

        total = len(finals) + len(fails)
        accuracy = 100 * correct_num / total if total else 0.0
        report: dict[str, float | str | list[float]] = {
            "score": accuracy,
            "accuracy": accuracy,
            SCORE_KEY_FIELD: "accuracy",
            DENOMINATOR_FIELD: DENOMINATOR_REQUESTED,
        }

        wo_correct = sum(c for t, (c, _) in per_type.items() if t != CRITICAL_THINKING)
        # `+ untyped_fails` so this follows the DENOMINATOR_REQUESTED declared
        # above, as `score` does: a fail with no `raw_sample` cannot be shown to
        # be one of the `critical thinking` rows `gsmplus_wo_ncr` excludes, so
        # charging it scores it wrong rather than dropping it. Omitting it let
        # this co-headline read 100.0 while `score` read 50.0 on the same run.
        wo_total = (
            sum(n for t, (_, n) in per_type.items() if t != CRITICAL_THINKING)
            + untyped_fails
        )
        report["score_wo_critical_thinking"] = (
            100 * wo_correct / wo_total if wo_total else 0.0
        )
        grouping = self.problem_groups(finals)
        wo_grouping = (
            None
            if grouping is None
            # Restricted to the subset, so a repeated split still collapses the
            # copies of one problem rather than reading them as independent
            # questions.
            else ProblemGrouping(
                [grouping.keys[position] for position in wo_positions],
                len({grouping.keys[position] for position in wo_positions}),
            )
        )
        # Reported unconditionally, like `n_turns` elsewhere in the fleet: this
        # rate is always published, and a rate over 20 problems and one over 2000
        # are the same number and a different claim. The estimator below re-emits
        # the same value, which is what makes the two a pair rather than two
        # definitions of one key.
        #
        # Unrepeated -- every config in this tree -- each sample is its own
        # problem and this IS `wo_total`, the count the rate divides by. On a
        # repeated split the two nouns come apart, deliberately and in one
        # direction: `n_problems` above reads the whole split (so a problem whose
        # every copy failed still occupies a slot), while this counts the
        # non-critical-thinking problems the run actually OBSERVED, since a failed
        # sample's perturbation type lives on its `raw_sample` and its copy number
        # does not. So a wholly-failed non-CT problem stays in `wo_total` -- the
        # rate charges it as wrong, per DENOMINATOR_REQUESTED -- and is absent
        # here. Nothing published is wrong: `n_problems` cancels out of `p`
        # entirely (`interval_metrics` scales by G/D and divides by G), and a
        # smaller G only widens the interval. Aligning the two would mean
        # resolving each failed sample's copy number as well as its type, which is
        # a second grouping pass for a count that no shipped config can reach.
        report[WO_CRITICAL_THINKING_COUNT_FIELD] = float(
            wo_total if wo_grouping is None else wo_grouping.n_problems
        )
        for perturbation_type, (correct, seen) in sorted(per_type.items()):
            report[f"score_{_metric_key(perturbation_type)}"] = (
                100 * correct / seen if seen else 0.0
            )
        report["fails"] = len(fails)
        # `n_unextracted` is the format gate's own signal: without it the gate's
        # failure mode — a reasoning model returning empty content, scored
        # correct on `critical thinking` — is invisible in report.json.
        report.update(health_metrics(finals))
        # Two populations, so two intervals and two counts. The headline is over
        # the REQUESTED `total`; `score_wo_critical_thinking` is a co-headline
        # over its OWN subset (`wo_total`, untyped fails included), so it may not
        # borrow the headline's interval or its `n_problems`. The
        # per-perturbation keys have their own populations too and are out of
        # scope: one count per cell is a breakdown, not a headline.
        return report | merge_metrics(
            interval_metrics(
                first,
                denominator=total,
                group_keys=None if grouping is None else grouping.keys,
                n_problems=None if grouping is None else grouping.n_problems,
                # `accuracy` is `score` under its own name, so it carries the same
                # interval. `score_wo_critical_thinking` is NOT an alias -- it is a
                # different number over a different population -- and neither are
                # the per-perturbation keys.
                aliases=("accuracy",),
            ),
            metric_interval(
                "score_wo_critical_thinking",
                wo_first,
                denominator=wo_total,
                group_keys=None if wo_grouping is None else wo_grouping.keys,
                n_problems=None if wo_grouping is None else wo_grouping.n_problems,
                unit=WO_CRITICAL_THINKING_COUNT_FIELD,
            ),
        )
