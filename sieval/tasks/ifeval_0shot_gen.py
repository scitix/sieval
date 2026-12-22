from typing import override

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
    DENOMINATOR_JUDGED,
    SCORE_KEY_FIELD,
    interval_metrics,
    merge_metrics,
    metric_interval,
)
from sieval.datasets import IFEvalDatasetSample

# Grading is per prompt-level ("did the response follow *every* constraint") and
# instruction-level ("what fraction of its constraints did it follow"), each under a
# strict and a loose reading. `strict` is the headline: the task's `score` is the
# strict prompt-level accuracy.
_GRADES = ("strict", "loose")


@sieval_task(
    name="ifeval_0shot_gen",
    display_name="IFEval (0-shot, generative)",
    description=(
        "Instruction-Following Eval — 541 prompts with verifiable constraints."
    ),
    eval_mode=EvalMode.GEN,
    n_shot=0,
    tags=("english", "open-ended"),
    deps_group="ifeval",
    model_type="chat",
    reference_kind="value",
    reference_impl=ReferenceImpl(
        source="google-research/instruction_following_eval",
        url="https://github.com/google-research/google-research/blob/f97f6adab57bd3065b24169bcfc559dc34d0db84/instruction_following_eval/evaluation_lib.py",
        notes=(
            "evaluation_lib + instructions_registry vendored from google-research. "
            "Three of the 25 checkers grade something other than what their own "
            "instruction says (length_constraints:nth_paragraph_first_word, "
            "keywords:letter_frequency, change_case:english_capital). Kept as-is "
            "here, per the unqualified-name rule; ifeval_0shot_gen_fixed repairs "
            "them and carries the measured delta."
        ),
    ),
)
class IFEvalZeroShotGenTask(
    Task[
        IFEvalDatasetSample,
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
    postprocess_from_inference = True

    def __init__(self, dataset, model, name: str | None = None):
        super().__init__(dataset=dataset, model=model, name=name)

    def _instruction_dict(self) -> dict[str, type] | None:
        """Registry the checkers are looked up in; ``None`` is the vendored one.

        The single seam ``ifeval_0shot_gen_fixed`` needs. Everything else about
        how a sample is prompted, graded and pooled is shared, so overriding this
        cannot make the two tasks differ in any other way.
        """
        return None

    @override
    async def preprocess(self, raw, ctx):
        return build_prompt_record(
            [{"role": "user", "content": raw["prompt"]}],
            # The "ground truth" is the constraint set the response must satisfy.
            reference=list(raw["instruction_id_list"]),
            extra={
                "key": raw["key"],
                "kwargs": self._clean_kwargs(raw["kwargs"]),
            },
        )

    @override
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"])

    @override
    async def postprocess(self, inf, ctx):
        # Open-ended task: the response *is* the answer, so no extraction step.
        # A blank response still normalizes to None, so `extracted` stays a real
        # signal -- pre-protocol, an empty string here was what tripped the
        # empty-postprocess anomaly rule, and that coverage must not be lost.
        text = inf.texts[0]  # n=1, only one choice
        return build_prediction_record([text if text.strip() else None])

    @override
    async def feedback(self, post, ctx):
        # Graded here rather than in report() so every sample's verdict is on disk
        # and inspectable. Both graders are pure per-sample -- their only use of the
        # response map is `prompt_to_response[inp.prompt]` -- so scoring one sample
        # at a time is equivalent to upstream's whole-set call.
        from sieval.community.instruction_following_eval.evaluation_lib import (
            InputExample,
            test_instruction_following_loose,
            test_instruction_following_strict,
        )

        graders = {
            "strict": test_instruction_following_strict,
            "loose": test_instruction_following_loose,
        }

        raw = ctx.raw_sample
        prompt = raw["prompt"]
        instruction_ids = list(raw["instruction_id_list"])
        response = post["rollouts"][0].get("prediction") or ""
        inp = InputExample(
            key=raw["key"],
            instruction_id_list=instruction_ids,
            prompt=prompt,
            kwargs=self._clean_kwargs(raw["kwargs"]),
        )

        # Both readings are co-equal published metrics, so both go in `metrics`;
        # strict is merely the one the headline points at. The per-instruction
        # lists stay in `extra` -- they are which constraints passed, and
        # report() pools those raw counts rather than averaging the rates here.
        metrics: dict[str, bool | float] = {}
        detail = {}
        instruction_dict = self._instruction_dict()
        for grade in _GRADES:
            out = graders[grade](
                inp, {prompt: response}, instruction_dict=instruction_dict
            )
            followed = list(out.follow_instruction_list)
            metrics[f"{grade}_follow_all"] = out.follow_all_instructions
            metrics[f"{grade}_instruction_level"] = (
                sum(followed) / len(followed) if followed else 0.0
            )
            detail[grade] = {"follow_instruction_list": followed}

        # Derived, not recomputed, so the headline cannot disagree with the set.
        correct = bool(metrics["strict_follow_all"])
        score = float(metrics["strict_instruction_level"])
        return True, build_judgement_record(
            instruction_ids,
            [build_rollout_judgement(0, correct, score=score, metrics=metrics)],
            score=score,
            metrics=metrics,
            extra={"key": raw["key"], **detail},
        )

    @override
    async def report(self, finals, fails):
        results: dict[str, float | str | list[float]] = {"fails": len(fails)}
        judgements = [f.feedback_result for f in finals]
        for grade in _GRADES:
            prompt_total = len(judgements)
            prompt_correct = sum(
                1 for j in judgements if j["metrics"][f"{grade}_follow_all"]
            )
            # Pooled from raw counts, not averaged from the per-sample rates in
            # `metrics` -- the two differ when samples carry different counts.
            followed = [
                j["extra"][grade]["follow_instruction_list"] for j in judgements
            ]
            instruction_total = sum(len(f) for f in followed)
            instruction_correct = sum(sum(f) for f in followed)

            prompt_level = prompt_correct / prompt_total if prompt_total else 0.0
            # `accuracy` and `prompt_level_accuracy` measure the same thing (upstream
            # computes them by two different routes); both are reported to keep the
            # published key set intact.
            results[f"{grade}_accuracy"] = prompt_level * 100
            results[f"{grade}_prompt_level_accuracy"] = prompt_level * 100
            results[f"{grade}_instruction_level_accuracy"] = (
                instruction_correct / instruction_total * 100
                if instruction_total
                else 0.0
            )
        # hard code score as strict prompt-level accuracy
        results["score"] = results["strict_prompt_level_accuracy"]
        # Four co-equal published rates (strict/loose x prompt/instruction), so
        # which one `score` is cannot be inferred from the value alone. The
        # denominator is the judged set: `prompt_total` counts judgements, and a
        # pipeline failure is reported in `fails` rather than scored as a
        # followed-nothing prompt.
        results[SCORE_KEY_FIELD] = "strict_prompt_level_accuracy"
        results[DENOMINATOR_FIELD] = DENOMINATOR_JUDGED
        # The PROMPT axis of each grade -- exactly the quantities the four
        # prompt-level keys are means of, over the same `len(judgements)`
        # denominator. The `*_instruction_level_accuracy` siblings deliberately
        # get no interval: they pool over CONSTRAINTS, and a constraint count
        # moves with which prompts were sampled, so their resampling unit is not
        # the problem.
        strict_prompt = [
            1.0 if j["metrics"]["strict_follow_all"] else 0.0 for j in judgements
        ]
        loose_prompt = [
            1.0 if j["metrics"]["loose_follow_all"] else 0.0 for j in judgements
        ]
        grouping = self.problem_groups(finals)
        group_keys = None if grouping is None else grouping.keys
        n_problems = None if grouping is None else grouping.n_problems
        return results | merge_metrics(
            interval_metrics(
                strict_prompt,
                denominator=len(judgements),
                group_keys=group_keys,
                n_problems=n_problems,
                # Two aliases, because upstream publishes this one number by two
                # routes and this report keeps both key sets intact. All three
                # names are the same value, so all three carry the one interval.
                aliases=("strict_prompt_level_accuracy", "strict_accuracy"),
            ),
            # The LOOSE grade is a different number on the same prompts, not an
            # alias -- and it too is published under two names.
            metric_interval(
                "loose_prompt_level_accuracy",
                loose_prompt,
                denominator=len(judgements),
                group_keys=group_keys,
                n_problems=n_problems,
                aliases=("loose_accuracy",),
            ),
        )

    def _clean_kwargs(self, kwargs):
        # avoid hf datasets underlying Arrow sparse struct problem
        return [{k: v for k, v in d.items() if v is not None} for d in kwargs]
