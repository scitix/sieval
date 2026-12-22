"""Replay only local task code with recorded candidate responses.

AI-Generated Code - GPT-6 (OpenAI)
"""

from dataclasses import replace
from typing import Any

from sieval.core.models import Model, ModelOutput
from sieval.core.models.budget import WindowSizing
from sieval.core.models.overflow import OverflowScope, overflow_scope
from sieval.core.models.replay import CallTrace, ReplayMiss, trace_calls
from sieval.core.tasks.context import TaskContext, TaskStage, TaskStageOutput
from sieval.core.tasks.run_meta import model_call_key
from sieval.core.tasks.task import Task
from sieval.core.utils.meta import build_stage_meta


def responses(value: Any) -> list[ModelOutput]:
    if isinstance(value, ModelOutput):
        return [value]
    if isinstance(value, list) and all(isinstance(v, ModelOutput) for v in value):
        return value
    return []


def recorded_calls(
    ctx: TaskContext, stage: TaskStage, outputs: list[ModelOutput]
) -> list[tuple[str, ModelOutput]]:
    entries = ctx.stage_meta.get(stage.value)
    if not entries or len(entries) != 1 or entries[0].get("context_overflow"):
        return []
    keys = entries[0].get("identity") or {}
    pairs = []
    for index, output in enumerate(outputs):
        key = keys.get(f"request.{index}")
        if not key:
            return []
        pairs.append((key, output))
    return pairs


def legacy_request(old: TaskContext, model: Model) -> dict[str, object] | None:
    """Only the audited, direct, text-only OpenAI chat path can be reconstructed."""
    entries = old.stage_meta.get(TaskStage.INFERRED.value)
    if not entries or len(entries) != 1 or "identity" in entries[0]:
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
    if not isinstance(out, ModelOutput) or not isinstance(pre, dict):
        return None
    params = out.request_params
    messages = pre.get("prompt")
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
) -> TaskContext | None:
    """Rebuild reference and inputs, retaining only proven model responses."""
    previous = recorded_calls(old, TaskStage.INFERRED, responses(old.infer_result))
    legacy = legacy_request(old, model) if not previous and allow_legacy else None
    if legacy is not None and isinstance(old.infer_result, ModelOutput):
        previous = [("", old.infer_result)]
    if not previous or old.iteration or old.repeat_index != fresh.repeat_index:
        return None
    trace = CallTrace(
        {id(model): "candidate"}, previous, offline=True, legacy_chat=legacy
    )
    try:
        with trace_calls(CallTrace({}, offline=True)):
            pre = await task.preprocess(fresh.raw_sample, fresh)
        if isinstance(pre, TaskStageOutput):
            return None
        meta = build_stage_meta()
        meta["identity"] = stamp
        current = fresh.to_preprocessed(pre, meta=meta)
        with trace_calls(trace), overflow_scope(OverflowScope(model, sizing=sizing)):
            result = await task.infer(pre, current)
    except ReplayMiss:
        if trace.reused and trace.reused < len(previous):
            prefixes[fresh.sample_id] = CallTrace(trace.roles, previous[: trace.reused])
        return None
    except Exception:
        # Execution owns normal errors, retry classification and diagnostics.
        return None
    if trace.reused != len(previous) or not trace.stamps(list(responses(result))):
        return None
    stages = {**old.stage_meta, TaskStage.PREPROCESSED.value: [meta]}
    if legacy is not None:
        inferred = dict(stages[TaskStage.INFERRED.value][0])
        inferred["identity"] = trace.stamps(list(responses(result)))
        stages[TaskStage.INFERRED.value] = [inferred]
    return replace(
        old,
        raw_sample=fresh.raw_sample,
        preprocess_result=pre,
        infer_result=result,
        stage_meta=stages,
    )
