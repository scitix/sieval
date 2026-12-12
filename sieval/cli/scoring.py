"""Instance-bound readiness checks for input scores and top-k breadth.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Mapping
from typing import Any

from anyio.to_thread import run_sync

from sieval.cli.resolution import config_task_candidates
from sieval.core.models.constraints import BREADTH, CACHE
from sieval.core.models.model import Model
from sieval.core.tasks.run_meta import digest

_PROMPT = "Compute the sum of the first ten positive integers. The result is"


async def _probe_input_scoring(model: Model) -> dict[str, Any]:
    """Exercise the selected frontend twice on identical text.

    A successful pair demonstrates coverage on this route, not that every
    replica has its cache off. Keep per-response checks active.
    """
    engine = model.deployment.engine.engine_id
    rule = CACHE[engine]
    counts = []
    for _ in range(2):
        result = await model.alogprobs(_PROMPT, echo=True, logprobs=0, max_tokens=1)
        usage = result.usage
        if not usage or usage["input_tokens"] < 2:
            raise ValueError(f"{rule.id}: cannot verify prompt length")
        length = usage["input_tokens"]
        if (
            not result.logprobs
            or len(result.logprobs) < length
            or any(v is None for v in result.logprobs[1:length])
        ):
            raise ValueError(f"{rule.id}: incomplete prompt scores")
        counts.append(length)
    if counts[0] != counts[1]:
        raise ValueError(f"{rule.id}: inconsistent prompt counts")
    return {"source": rule.source, "prompt_positions": counts}


async def sglang_radix_truncation(model: Model) -> dict[str, Any]:
    if model.deployment.engine.engine_id != "sglang":
        raise ValueError("sglang_radix_truncation needs SGLang")
    return await _probe_input_scoring(model)


async def vllm_echo_prefix_cache(model: Model) -> dict[str, Any]:
    if model.deployment.engine.engine_id != "vllm":
        raise ValueError("vllm_echo_prefix_cache needs vLLM")
    return await _probe_input_scoring(model)


async def vllm_max_logprobs_default(model: Model, minimum: int) -> dict[str, Any]:
    """Measure a lower bound for this instance. Never assume a default."""
    if (
        model.deployment.engine.engine_id != "vllm"
        or type(minimum) is not int
        or minimum < 1
    ):
        raise ValueError("vllm_max_logprobs_default needs vLLM and a positive breadth")
    result = await model.alogprobs(_PROMPT, echo=False, logprobs=minimum, max_tokens=1)
    width = len(result.top_logprobs[0]) if result.top_logprobs else 0
    if width < minimum:
        raise ValueError(f"{BREADTH.id}: requested {minimum}, observed {width}")
    return {"source": BREADTH.source, "observed": width, "requested": minimum}


async def scoring_evidence(
    model: Model, *, score: bool, breadth: int
) -> dict[str, Any]:
    deployment = model.deployment
    engine = deployment.engine.engine_id
    facts = deployment.facts
    checks: list[dict[str, Any]] = []
    if score and engine in CACHE:
        rule = CACHE[engine]
        if facts.prefix_cache_enabled is True:
            raise ValueError(f"{rule.id}: {rule.remedy}")
        if facts.prefix_cache_enabled is None:
            probe = (
                sglang_radix_truncation
                if engine == "sglang"
                else vllm_echo_prefix_cache
            )
            checks.append(await probe(model))
        else:
            checks.append({"source": rule.source, "prefix_cache_enabled": False})
    if breadth and engine == BREADTH.scope:
        maximum = facts.max_top_logprobs
        if maximum is None:
            checks.append(await vllm_max_logprobs_default(model, breadth))
        elif maximum != -1 and maximum < breadth:
            raise ValueError(f"{BREADTH.id}: {maximum} below {breadth}")
        else:
            checks.append({"source": BREADTH.source, "max_top_logprobs": maximum})
    return {
        "engine": engine,
        "version": facts.engine_version,
        "dialect": model.dialect_id,
        "deployment": deployment.fingerprint,
        "checks": checks,
    }


async def verify_scoring(
    config: Mapping[str, Any],
    models: Mapping[str, Model],
    tasks: set[str],
    *,
    unlaunched: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Only score active roots. A warm probe must hit the actual candidate dialect."""
    required: dict[str, tuple[bool, int]] = {}
    candidates = await run_sync(config_task_candidates, config)
    for task, (root, req) in candidates.items():
        if (
            root in unlaunched
            or task not in tasks
            or not (req.input_scoring or req.min_top_logprobs)
        ):
            continue
        key = config["tasks"][task].get("model") or root
        score, width = required.get(key, (False, 0))
        required[key] = (
            score or req.input_scoring,
            max(width, req.min_top_logprobs or 0),
        )
    results = {}
    for key, (scoring, width) in sorted(required.items()):
        if key not in models:
            raise ValueError(f"missing scoring model {key}")
        results[key] = await scoring_evidence(models[key], score=scoring, breadth=width)
    return results


def probe_record(
    evidence: Mapping[str, Any], *, image_digest: str, launch: Mapping[str, Any]
) -> dict[str, Any]:
    """A portable observation must identify the engine build and exact launch."""
    if (
        not evidence.get("version")
        or not image_digest
        or not launch
        or not evidence.get("checks")
    ):
        raise ValueError(
            "probe evidence requires version, image, launch and observations"
        )
    return {**evidence, "image_digest": image_digest, "launch_digest": digest(launch)}
