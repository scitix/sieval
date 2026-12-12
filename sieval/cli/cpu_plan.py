"""Serializable CPU plan and fail-closed binding of runtime facts.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Mapping, Sequence
from typing import Any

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

PLAN_VERSION = 1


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
    work: Mapping[str, dict[str, int]] | None = None,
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


def verify_plan(
    plan: Mapping[str, Any],
    facts: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    expected_digest: str,
) -> None:
    """Check the frozen artifact and actual per-group root facts before work."""
    if (
        type(plan.get("plan_version")) is not int
        or plan.get("plan_version") != PLAN_VERSION
    ):
        raise ValueError("unsupported CPU plan version")
    if (
        plan.get("input_digest") != expected_digest
        or digest({k: v for k, v in plan.items() if k != "input_digest"})
        != expected_digest
    ):
        raise ValueError("CPU plan digest mismatch")
    for check in plan["pending_checks"]:
        key = check["root"]
        actual = facts.get(check["group"], {}).get(key)
        if not isinstance(actual, Mapping):
            raise ValueError(f"missing binding for {key}")
        for field, want in check["required"].items():
            value = actual.get(field)
            if (
                field == "max_top_logprobs"
                and type(value) is int
                and (value == -1 or value >= want)
            ):
                continue
            if type(value) is not type(want) or value != want:
                raise ValueError(f"{key}: missing or conflicting {field}")
