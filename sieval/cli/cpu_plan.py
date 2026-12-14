"""Serializable CPU plan and fail-closed binding of runtime facts.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sieval.core.models.model import Model

from sieval.cli.resolution import config_task_candidates
from sieval.cli.serving import ServingGroup, task_context_needs
from sieval.core.models.constraints import (
    ANTHROPIC_MAX,
    BREADTH,
    CACHE,
    ECHO,
    NATIVE_MIN,
)
from sieval.core.tasks.run_meta import RESULT_SCHEMA_VERSION, digest

PLAN_VERSION = 2


def _intent(value: Any) -> Any:
    """Do not emit credentials, or use a credential hash as an identity."""
    if isinstance(value, Mapping):
        return {
            k: _intent(v)
            for k, v in value.items()
            if k
            not in {
                "api_key",
                "api_key_env",
                "api_base",
                "authorization",
                "headers",
                "env",
                "result_dir",
                "client_timeout",
                "max_retries",
                "concurrency_limit",
            }
        }
    if isinstance(value, (tuple, list)):
        return [_intent(v) for v in value]
    return value


def cpu_plan(
    config: Mapping[str, Any],
    groups: Sequence[ServingGroup],
    *,
    roles: Mapping[str, set[str]],
    identities: Mapping[str, dict[str, str | None]],
    launches: Mapping[str, set[str]],
    artifacts: Mapping[str, str],
    dialects: Mapping[str, str] | None = None,
    work: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bind a checked grouping to frozen inputs, with no launch or model call.

    Include immutable image, bundle and checkpoint revisions in *artifacts*
    when caching beyond one process. Only their aggregate digest is exported.
    """
    needs = task_context_needs(config)
    candidates = config_task_candidates(config)
    models = config.get("models", {})
    pending: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []
    for group in groups:
        tasks: dict[str, Any] = {}
        roots: dict[str, Any] = {}
        constraints: list[dict[str, Any]] = []
        for name in sorted(group.tasks):
            root = candidates[name][0] if name in candidates else None
            need = needs.get(name)
            window = group.windows.get(name)
            cfg = config["tasks"][name]
            budget = need.budget if need else None
            source = (
                ("token_budget" if "token_budget" in cfg else "output_budget_for")
                if budget
                else (need.source if need else None)
            )
            tasks[name] = {
                "root": root,
                "work": (work or {}).get(name),
                "input_scoring": bool(root and candidates[name][1].input_scoring),
                "other_roots": sorted(roles.get(name, ())),
                "source": source,
                "tokens": need.tokens if need else None,
                "floor": need.floor if need else None,
                "budget": budget.to_json() if budget else None,
                "context": window.record() if window else None,
            }
            if not identities.get(name) or (
                root and not identities[name].get("inference")
            ):
                diagnostics.append({"task": name, "code": "identity_unavailable"})
            for key in sorted(roles.get(name, set()) | ({root} if root else set())):
                model = models.get(key, {})
                launch = group.plans.get(key)
                expected = roots.setdefault(
                    key,
                    {
                        "engine": launch.backend if launch else model.get("engine"),
                        "window": model.get("context_limit"),
                        "launch": key in launches.get(group.key, set()),
                        "native": (model.get("context") or {}).get("native"),
                        "dialect": (dialects or {}).get(key, model.get("dialect")),
                        "concurrency_limit": model.get("concurrency_limit"),
                    },
                )
                if key == root:
                    engine = expected["engine"]
                    req = candidates[name][1]
                    for check, applies in (
                        (NATIVE_MIN, req.input_scoring or req.sampled_logprobs),
                        (ECHO, req.input_scoring),
                        (ANTHROPIC_MAX, True),
                    ):
                        if applies and expected["dialect"] == check.scope:
                            constraints.append(
                                {
                                    "id": check.id,
                                    "source": check.source,
                                    "task": name,
                                    "root": root,
                                    "phase": "request",
                                }
                            )
                    if engine in CACHE and req.input_scoring:
                        rule = CACHE[engine]
                        expected["prefix_cache_enabled"] = False
                        constraints.append(
                            {
                                "id": rule.id,
                                "source": rule.source,
                                "task": name,
                                "root": root,
                                "params": {rule.disable: True},
                            }
                        )
                    if engine == BREADTH.scope and req.min_top_logprobs:
                        width = req.min_top_logprobs
                        expected["max_top_logprobs"] = max(
                            width, expected.get("max_top_logprobs", 0)
                        )
                        constraints.append(
                            {
                                "id": BREADTH.id,
                                "source": BREADTH.source,
                                "task": name,
                                "root": root,
                                "params": {BREADTH.option: width},
                            }
                        )
                    if window:
                        expected["window"] = window.window
                        expected["native"] = window.native
                    if getattr(budget, "max_total_tokens", None) is not None:
                        expected["counts_prompt"] = True
        for key, expected in sorted(roots.items()):
            pending.append(
                {
                    "group": group.key,
                    "root": key,
                    "required": {
                        k: v
                        for k, v in expected.items()
                        if k not in {"launch", "native", "concurrency_limit"}
                        and v is not None
                    },
                }
            )
        entries.append(
            {
                "key": group.key,
                "launches": sorted(launches.get(group.key, ())),
                "constraints": constraints,
                "tasks": tasks,
                "roots": roots,
                "reason": sorted({w.method for w in group.windows.values()})
                or ["endpoint"],
                "headroom": {
                    key: item.to_json() for key, item in sorted(group.headroom.items())
                },
            }
        )
    payload = {
        "plan_version": PLAN_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "groups": entries,
        "stage_identities": dict(identities),
        "pending_checks": pending,
        "diagnostics": diagnostics,
        "source_digest": digest([_intent(config), dict(artifacts)]),
    }
    return {**payload, "input_digest": digest(payload)}


def _check_digest(plan: Mapping[str, Any], expected_digest: str) -> None:
    if (
        type(plan.get("plan_version")) is not int
        or plan["plan_version"] != PLAN_VERSION
    ):
        raise ValueError("unsupported CPU plan version")
    if (
        plan.get("input_digest") != expected_digest
        or digest({k: v for k, v in plan.items() if k != "input_digest"})
        != expected_digest
    ):
        raise ValueError("CPU plan digest mismatch")


def scheduling_facts(
    plan: Mapping[str, Any],
    *,
    service_roots: Sequence[str] = (),
    engine: str | None = None,
    commands: Sequence[Sequence[str]] = (),
) -> dict[str, Any]:
    """Read only the bound plan when placing work on a checked reservation.

    Called inside the evaluator image. A remote model can need requests
    without launching a local engine. Conversely a grader alone can launch
    an engine when all candidate inference was reused.
    """
    _check_digest(plan, plan["input_digest"])
    if (
        type(plan["result_schema_version"]) is not int
        or plan["result_schema_version"] != RESULT_SCHEMA_VERSION
    ):
        raise ValueError("unsupported result schema")
    tasks: dict[str, Any] = {}
    serving: dict[str, Any] = {}
    groups: dict[str, Any] = {}
    launches: set[str] = set()
    candidate_launch = False
    for group in plan["groups"]:
        key = group["key"]
        if not isinstance(key, str) or key in serving or not group["tasks"]:
            raise ValueError("invalid CPU plan group")
        active = group["launches"]
        if not isinstance(active, list) or not all(isinstance(k, str) for k in active):
            raise ValueError("invalid CPU plan launches")
        launches.update(active)
        contexts = {}
        limits: dict[str, int | str | None] = {}
        for name, binding in group["roots"].items():
            limit = binding["concurrency_limit"]
            if isinstance(limit, dict):
                limit = f"auto <= {limit['auto']}"
            limits[name] = limit
        for task, entry in group["tasks"].items():
            if task in tasks:
                raise ValueError(f"duplicate CPU plan task {task}")
            root = entry["root"]
            if root is not None and root not in group["roots"]:
                raise ValueError(f"missing CPU plan root {root}")
            if root in active:
                candidate_launch = True
            work = entry["work"]
            for field in ("to_infer", "to_grade"):
                if (
                    not isinstance(work, dict)
                    or type(work.get(field)) is not int
                    or work[field] < 0
                ):
                    raise ValueError(f"{task}: expected a nonnegative {field}")
            tasks[task] = {**work, "needs_inference": work["to_infer"] > 0}
            context = entry["context"]
            if context and context["window"] is not None:
                contexts[task] = context
            if root in service_roots and entry["input_scoring"] and engine == "sglang":
                if group["roots"][root]["dialect"] != "sglang_native":
                    raise ValueError(
                        f"{task}: scoring input on SGLang requires sglang_native"
                    )
                flag = CACHE["sglang"].disable
                if any("--" + flag.replace("_", "-") not in argv for argv in commands):
                    raise ValueError(
                        f"{task}: scoring input on SGLang needs {flag} on each replica"
                    )
        names = sorted(group["tasks"])
        serving[key] = {
            "tasks": names,
            "contexts": contexts,
            "windows": {k: v["window"] for k, v in contexts.items()},
            "needs_inference": bool(active),
        }
        groups[key] = {
            "tasks": names,
            "roots": limits,
            "rules": sorted({rule["id"] for rule in group["constraints"]}),
        }
    if not tasks:
        raise ValueError("empty CPU plan")
    return {
        "digest": plan["input_digest"],
        "tasks": tasks,
        "serving": serving,
        "launches": sorted(launches),
        "needs_inference": candidate_launch,
        "groups": groups,
        "pending": len(plan["pending_checks"]),
        "diagnostics": len(plan["diagnostics"]),
    }


def verify_plan(
    plan: Mapping[str, Any],
    facts: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    expected_digest: str,
    active_group: str | None = None,
) -> None:
    """Check the frozen artifact and actual per-group root facts before work."""
    _check_digest(plan, expected_digest)
    if active_group is not None and not any(
        group["key"] == active_group for group in plan["groups"]
    ):
        raise ValueError("unknown CPU plan group")
    for check in plan["pending_checks"]:
        if active_group is not None and active_group != check["group"]:
            continue
        key = check["root"]
        actual = facts.get(check["group"], {}).get(key)
        if not isinstance(actual, Mapping):
            raise ValueError(f"missing binding for {key}")
        if active_group is not None and actual.get("unlaunched") is True:
            selected = next(g for g in plan["groups"] if g["key"] == active_group)
            if not selected["roots"][key]["launch"]:
                continue
        for field, want in check["required"].items():
            value = actual.get(field)
            if (
                field == "prefix_cache_enabled"
                and want is False
                and value is None
                and actual.get("verified_prompt_scores") is True
            ):
                continue
            if (
                field == "max_top_logprobs"
                and type(value) is int
                and (value == -1 or value >= want)
            ):
                continue
            if type(value) is not type(want) or value != want:
                raise ValueError(f"{key}: missing or conflicting {field}")


def verify_session(
    plan: Mapping[str, Any],
    expected_digest: str,
    *,
    group: str | None,
    tasks: frozenset[str] | None,
    models: Mapping[str, "Model"],
    window: Callable[[str], int | None],
    scoring: Mapping[str, Any],
    unlaunched: frozenset[str],
) -> None:
    """Check each live root after reconciliation and before starting runners."""
    from sieval.core.models.budget import COUNTING_ENGINES

    entry = next((g for g in plan["groups"] if g["key"] == group), None)
    if group is None or entry is None or set(entry["tasks"]) != tasks:
        raise ValueError("CPU plan task selection changed")
    actual: dict[str, dict[str, Any]] = {}
    for key, root in entry["roots"].items():
        if key in unlaunched:
            if root["launch"]:
                raise ValueError(f"{key}: planned deployment did not start")
            actual[key] = {"unlaunched": True}
            continue
        if key not in models:
            raise ValueError(f"missing binding for {key}")
        model = models[key]
        deployment = model.deployment
        facts = deployment.facts
        engine = deployment.engine.engine_id
        width = facts.max_top_logprobs
        scored = False
        for evidence in scoring.values():
            if evidence["deployment"] != deployment.fingerprint:
                continue
            for check in evidence["checks"]:
                if "prompt_positions" in check:
                    scored = True
                if "observed" in check and width != -1:
                    width = max(width or 0, check["observed"])
        actual[key] = {
            "engine": engine,
            "dialect": model.dialect_id,
            "window": facts.context_tokens
            if facts.context_tokens is not None
            else window(key),
            "prefix_cache_enabled": facts.prefix_cache_enabled,
            "verified_prompt_scores": scored,
            "max_top_logprobs": width,
            # Capability only. The request path still requires a successful
            # tokenization of each rendered request for max_total_tokens.
            "counts_prompt": engine in COUNTING_ENGINES
            and facts.tokenizer_available is not False,
        }
    verify_plan(
        plan, {group: actual}, expected_digest=expected_digest, active_group=group
    )
