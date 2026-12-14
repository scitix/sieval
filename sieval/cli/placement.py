"""Describe actual scoring targets without changing a signed CPU plan.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Mapping, Sequence
from typing import Any

from sieval.core.models.constraints import BREADTH, CACHE


def _check_replica(
    label: str, engine: str, params: Mapping[str, Any], argv: Sequence[str]
) -> None:
    if isinstance(argv, str) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError(f"{label}: expected a launch argv")
    # A second flag can override the first. Refuse ambiguity instead of
    # guessing which spelling or ordering the server parser accepts.
    options: dict[str, list[str | None]] = {}
    for i, arg in enumerate(argv):
        if arg == "--":
            break
        if not arg.startswith("--"):
            continue
        name, equals, value = arg[2:].partition("=")
        key = name.replace("-", "_")
        if equals:
            options.setdefault(key, []).append(value)
        elif key == BREADTH.option and i + 1 < len(argv):
            options.setdefault(key, []).append(argv[i + 1])
        else:
            options.setdefault(key, []).append(None)
    if engine in CACHE:
        flag = CACHE[engine].disable
        if flag in params and (
            options.get(flag) != [None]
            or (engine == "vllm" and "enable_prefix_caching" in options)
        ):
            raise ValueError(f"{label}: scoring input needs {flag} on each replica")
    if width := params.get(BREADTH.option):
        values = options.get(BREADTH.option, [])
        value = values[0] if len(values) == 1 else None
        if value != "-1" and not (
            value and value.isascii() and value.isdecimal() and int(value) >= width
        ):
            raise ValueError(f"{label}: require one max_logprobs >= {width} or -1")


def scoring_targets(
    plan: Mapping[str, Any],
    service_roots: Sequence[str],
    engine: str | None,
    commands: Sequence[Sequence[str]],
) -> list[dict[str, Any]]:
    """One Service has one physical budget, even when several tasks share it.

    A local launcher may isolate scoring. A fixed endpoint cannot be split
    by inventing another address. Report its requirements for instance checks.
    """
    targets: dict[tuple[str, str, str], dict[str, Any]] = {}
    for group in plan["groups"]:
        for name, task in sorted(group["tasks"].items()):
            root = task["root"]
            if not root or not task["work"]["to_infer"]:
                continue
            binding = group["roots"][root]
            managed = root in service_roots
            backend = engine if managed else binding["engine"]
            if managed and binding["engine"] and engine != binding["engine"]:
                raise ValueError(
                    f"{name}: Service engine must match {binding['engine']}"
                )
            if managed:
                key = ("service", "", "")
            elif root in group["launches"]:
                key = ("local", group["key"], root)
            else:
                key = ("endpoint", "", root)
            target = targets.setdefault(
                key,
                {
                    "kind": key[0],
                    "group": key[1] or None,
                    "engine": backend,
                    "roots": [],
                    "tasks": [],
                    "params": {},
                    "checks": [],
                },
            )
            target["tasks"].append(name)
            if root not in target["roots"]:
                target["roots"].append(root)
            params = target["params"]
            if task["input_scoring"]:
                if backend == "sglang" and binding["dialect"] != "sglang_native":
                    raise ValueError(
                        f"{name}: scoring input on SGLang requires sglang_native"
                    )
                if managed and backend not in CACHE:
                    raise ValueError(
                        f"{name}: unsupported scoring Service engine {backend}"
                    )
                if backend in CACHE:
                    params[CACHE[backend].disable] = True
                if "input_scoring" not in target["checks"]:
                    target["checks"].append("input_scoring")
            for rule in group["constraints"]:
                if rule["id"] == BREADTH.id and rule["task"] == name:
                    width = rule["params"][BREADTH.option]
                    params[BREADTH.option] = max(params.get(BREADTH.option, 0), width)
                    if "breadth" not in target["checks"]:
                        target["checks"].append("breadth")
    for key, target in sorted(targets.items()):
        for field in ("tasks", "roots", "checks"):
            target[field].sort()
        if key[0] == "service" and target["params"]:
            label = ", ".join(target["tasks"])
            if not commands:
                raise ValueError(
                    f"{label}: missing Service launch commands for scoring"
                )
            for index, argv in enumerate(commands):
                _check_replica(
                    f"{label} replica {index + 1}", engine or "", target["params"], argv
                )
            target["replicas_checked"] = len(commands)
    return [targets[key] for key in sorted(targets)]
