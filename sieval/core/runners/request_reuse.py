"""Replay only local task code with recorded candidate responses.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from sieval.core.models import (
    CapabilityEvidence,
    Model,
    ModelIdentity,
    ModelOutput,
    ModelProvenance,
)
from sieval.core.models.budget import WindowSizing
from sieval.core.models.overflow import OverflowScope, overflow_scope
from sieval.core.models.replay import (
    CallTrace,
    ReplayMiss,
    response_fingerprint,
    trace_calls,
)
from sieval.core.tasks.context import TaskContext, TaskStage, TaskStageOutput
from sieval.core.tasks.records import iter_grader_outputs
from sieval.core.tasks.run_meta import digest, judge_identities, model_call_key
from sieval.core.tasks.task import Task
from sieval.core.utils.meta import build_stage_meta


def candidate_roles(
    model: Model, ctx: TaskContext, helpers: dict[int, str]
) -> dict[int, str]:
    """Equal prompts at distinct sample, repeat and turn positions are independent."""
    return {
        **{
            key: digest(
                ["helper", role, ctx.sample_id, ctx.repeat_index, ctx.iteration]
            )
            for key, role in helpers.items()
        },
        id(model): digest(
            ["candidate", ctx.sample_id, ctx.repeat_index, ctx.iteration]
        ),
    }


def responses(task: Task, value: Any) -> list[ModelOutput]:
    """Incomplete or legacy task values cannot supply replay evidence."""
    if value is None:
        return []
    try:
        outputs = task.inference_outputs(value)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return []
    return outputs if all(isinstance(v, ModelOutput) for v in outputs) else []


def recorded_calls(
    ctx: TaskContext, stage: TaskStage, outputs: list[ModelOutput]
) -> list[tuple[str, ModelOutput]]:
    entries = ctx.stage_meta.get(stage.value)
    if not entries or len(entries) != 1 or entries[0].get("context_overflow"):
        return []
    keys = entries[0].get("identity") or {}
    if keys.get(f"request.{len(outputs)}"):
        return []
    pairs = []
    for index, output in enumerate(outputs):
        key = keys.get(f"request.{index}")
        recorded = keys.get(f"response.{index}")
        if not key or not recorded or response_fingerprint(output) != recorded:
            return []
        pairs.append((key, output))
    return pairs


def inference_helpers(task: Task, weights: Mapping[str, str] | None) -> dict[str, str]:
    """Bind secondary calls to their exact model, dialect and weights.

    Grader comparisons can normalize service-specific name prefixes. A
    candidate request omits the model from its body digest, so keep the
    original identifier here as well as the normalized judge identity.
    """
    models = {
        k: v for k, v in task.judge_models().items() if k in task.replay_infer_roles
    }
    return {
        j["role"]: digest(
            [j, models[j["role"]].meta()["model"], models[j["role"]].dialect_id]
        )
        for j in judge_identities(models, {}, weights=weights)
    }


def judge_roles(task: Task, weights: dict[str, str]) -> dict[int, str]:
    """Bind the slot to one role, model, request defaults and weight version."""
    models = task.judge_models()
    if len({id(model) for model in models.values()}) != len(models):
        return {}
    return {
        id(models[judge["role"]]): digest(judge)
        for judge in judge_identities(models, {}, weights=weights)
    }


def recorded_judges(ctx: TaskContext) -> list[tuple[str, ModelOutput]]:
    """Use only complete, ordered, text grader responses from this record."""
    if ctx.iteration or ctx.stage != TaskStage.FINAL:
        return []
    outputs = []
    for item in iter_grader_outputs(ctx.feedback_result):
        if (
            not isinstance(item.get("model"), dict)
            or not isinstance(item.get("texts"), list)
            or not all(isinstance(text, str) for text in item["texts"])
            or any(k in item for k in ("tool_calls", "choice_logprobs"))
        ):
            return []
        try:
            # Grader records flatten typed provenance into plain JSON.
            # Feedback can inspect these fields just as on a live call.
            model = dict(item["model"])
            model.setdefault("api_base", None)
            if model.get("provenance") is not None:
                provenance = dict(model["provenance"])
                provenance["model_identity"] = ModelIdentity(
                    **provenance["model_identity"]
                )
                if provenance.get("capabilities") is not None:
                    provenance["capabilities"] = CapabilityEvidence(
                        **provenance["capabilities"]
                    )
                model["provenance"] = ModelProvenance(**provenance)
            fields: dict[str, Any] = {**item, "model": model}
            outputs.append(ModelOutput(**fields))
        except (KeyError, TypeError, ValueError):
            return []
    return recorded_calls(ctx, TaskStage.FEEDBACK, outputs)


def legacy_request(old: TaskContext, model: Model) -> dict[str, object] | None:
    """Only the audited, direct, text-only OpenAI chat path can be reconstructed."""
    entries = old.stage_meta.get(TaskStage.INFERRED.value)
    if (
        old.repeat_index is not None
        or not entries
        or len(entries) != 1
        or "identity" in entries[0]
    ):
        return None
    entry = entries[0]
    if entry.get("version", "").partition("+")[0] != "0.21.1" or entry.get(
        "context_overflow"
    ):
        return None
    calls = entry.get("model_calls")
    if not calls or len(calls) != 1 or model_call_key(calls[0]) != model.call_key():
        return None
    out = old.infer_result
    pre = old.preprocess_result
    if not isinstance(out, ModelOutput):
        return None
    params = out.request_params
    messages = pre.get("prompt") if isinstance(pre, dict) else pre
    if (
        not params
        or params != calls[0].get("request_params")
        or "messages" in params
        or "model" in params
        or not isinstance(messages, list)
        or not messages
        or not all(
            isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages
        )
    ):
        return None
    return {"messages": messages, **params}


async def refresh(
    task: Task,
    old: TaskContext,
    fresh: TaskContext,
    model: Model,
    sizing: WindowSizing | None,
    stamp: dict[str, str | None],
    prefixes: dict[str | int, CallTrace],
    allow_legacy: bool,
    helpers: dict[int, str],
) -> TaskContext | None:
    """Rebuild reference and inputs, retaining only proven model responses."""
    previous = recorded_calls(
        old, TaskStage.INFERRED, responses(task, old.infer_result)
    )
    legacy = legacy_request(old, model) if not previous and allow_legacy else None
    if legacy is not None and isinstance(old.infer_result, ModelOutput):
        previous = [("", old.infer_result)]
    if not previous or old.iteration or old.repeat_index != fresh.repeat_index:
        return None
    trace = CallTrace(
        candidate_roles(model, fresh, helpers),
        previous,
        offline=True,
        legacy_chat=legacy,
    )
    try:
        probe = CallTrace({}, offline=True)
        with trace_calls(probe):
            pre = await task.preprocess(fresh.raw_sample, fresh)
        if probe.missed or isinstance(pre, TaskStageOutput):
            return None
        meta = build_stage_meta()
        meta["identity"] = stamp
        current = fresh.to_preprocessed(pre, meta=meta)
        with trace_calls(trace), overflow_scope(OverflowScope(model, sizing=sizing)):
            result = await task.infer(pre, current)
    except ReplayMiss:
        if trace.reused:
            prefix = previous[: trace.reused]
            if all(
                response_fingerprint(out) == trace.outputs[i]
                for i, (_, out) in enumerate(prefix)
            ):
                prefixes[fresh.sample_id] = CallTrace(trace.roles, prefix)
        return None
    except Exception:
        # Execution owns normal errors, retry classification and diagnostics.
        return None
    stamps = trace.stamps(list(responses(task, result)))
    if not stamps:
        return None
    # Keep the original call provenance. Rebuild derived values from the
    # current inputs even when the underlying request stayed identical.
    if isinstance(result, TaskStageOutput) and isinstance(
        old.infer_result, TaskStageOutput
    ):
        result = replace(result, meta=old.infer_result.meta)
    stages = {**old.stage_meta, TaskStage.PREPROCESSED.value: [meta]}
    if trace.reused < len(previous):
        # A shortened dialogue consumed a verified prefix. Never carry the
        # discarded tail's call metadata into the next resume.
        shortened = build_stage_meta(*responses(task, result))
        shortened["identity"] = stamps
        stages[TaskStage.INFERRED.value] = [shortened]
        if isinstance(result, TaskStageOutput):
            result = replace(result, meta=shortened)
    elif legacy is not None:
        inferred = dict(stages[TaskStage.INFERRED.value][0])
        inferred["identity"] = stamps
        stages[TaskStage.INFERRED.value] = [inferred]
    return replace(
        old,
        raw_sample=fresh.raw_sample,
        preprocess_result=pre,
        infer_result=result,
        stage_meta=stages,
    )
