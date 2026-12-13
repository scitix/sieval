"""Reconcile serving with what tasks need: each task's context window, what a
model can serve (its ``context:`` block), the memory input scoring needs, and
the serving groups a run launches.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

import dataclasses
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from sieval.cli.resolution import (
    config_output_budgets,
    config_task_candidates,
    validate_named_config_map,
)
from sieval.core.models.budget import COUNTING_ENGINES, OutputBudget, TokenBudgetPolicy
from sieval.core.models.constraints import BREADTH, CACHE
from sieval.core.runners.barriers import BarrierHook
from sieval.core.tasks.run_meta import NUMERICS_PARAMS
from sieval.core.types import JSONValue
from sieval.infer.config import ParamValue
from sieval.infer.introspect import logit_shape, native_context_window
from sieval.infer.topology import DeploymentPlan

#: The engine parameter that sets the served context window, by backend.
CONTEXT_PARAMS: dict[str, str] = {"sglang": "context_length", "vllm": "max_model_len"}

#: The engine environment a scaled group launches with, by backend. SGLang
#: derives the unscaled window from a YaRN block naming
#: ``original_max_position_embeddings`` and refuses the planned one
#: (https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/configs/model_config.py#L1182-L1207);
#: ``context.max`` is the bound instead.
SCALING_ENV: dict[str, dict[str, str]] = {
    "sglang": {"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"}
}

#: The backends ``context.extrapolate`` is wired and measured on. vLLM's
#: ``VLLM_ALLOW_LONG_MAX_MODEL_LEN`` path is neither.
EXTRAPOLATE_BACKENDS = frozenset({"sglang"})

#: The serving group that holds every recipe plan and every task an
#: external endpoint serves.
DEFAULT_GROUP = "default"

_MAX_TOKENS_KEYS = ("max_tokens", "max_completion_tokens")

#: Prompt room under which a ``max_tokens`` task is warned about, and a
#: recipe window below native is raised to native. It refuses no run.
PROMPT_HEADROOM = 4096


#: The engine parameters the input-scoring headroom sets, by backend: the GPU
#: memory share taken up front, and the tokens of one prefill batch, which
#: bound the rows of logits it computes (SGLang charges every request of the
#: batch against it: ``rem_chunk_tokens`` in
#: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/managers/schedule_policy.py#L846).
#: SGLang only; vLLM's prompt-logprob path has no measured rule yet.
MEMORY_PARAMS: dict[str, str] = {"sglang": "mem_fraction_static"}
PREFILL_PARAMS: dict[str, str] = {"sglang": "chunked_prefill_size"}

#: Bytes per scored logit beyond the model dtype's: SGLang's worst case holds
#: three fp32 vocabulary rows per token (``matrices_per_chunk`` in
#: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/layers/logprob_processor.py#L561-L564).
SCORING_FP32_BYTES = 3 * 4

#: The most of one GPU's memory the reserve may take: a large vocabulary
#: shortens the prefill cap instead of shrinking the KV pool.
SCORING_RESERVE_SHARE = 0.10

#: The prefill cap is a multiple of this, unless one step exceeds the budget.
SCORING_PREFILL_STEP = 1024

#: The prefill cap never exceeds SGLang's own default on 80 to 160 GB GPUs.
SCORING_MAX_PREFILL = 8192


class ServingShortfallError(ValueError):
    """A task needs a longer context window than its model can serve."""


class ScoringHeadroomError(ValueError):
    """A pinned prefill cap needs more memory for its logits than the
    input-scoring budget allows."""


@dataclass(frozen=True, slots=True)
class ContextNeed:
    """The context window one task needs from its candidate root model.

    *tokens* counts the prompt, except for ``max_tokens`` (:func:`fits`).
    """

    root: str
    tokens: int
    source: str  # "min_context", "requires" or "max_tokens"
    #: The task's declared output budget, when its ``max_tokens`` is one:
    #: *tokens* is then its ceiling plus reserve.
    budget: OutputBudget | TokenBudgetPolicy | None = None
    #: The window the task needs whatever its budget says: its ``min_context``.
    #: A budget sizes each request, so it never lowers this floor; :func:`fits`
    #: checks both.
    floor: int = 0


def fits(need: ContextNeed, window: int, *, sized: bool = True) -> bool:
    """Whether *window* serves *need*: ``need <= window`` for a need that counts
    the prompt, ``max_tokens < window`` otherwise. The one rule for choosing
    and checking a window.

    A declared output budget fits any window that leaves a prompt room after
    its reserve: each request is sized to what the window leaves
    (:mod:`sieval.core.models.budget`). Not *sized*, for an engine that cannot
    count a prompt, it is the plain ``max_tokens`` it sends.
    """
    if need.budget is not None and sized:
        return need.floor <= window and need.budget.reserve + 1 < window
    if need.source == "max_tokens":
        return need.tokens < window
    return need.tokens <= window


@dataclass(frozen=True, slots=True)
class ModelContext:
    """What a root model's ``context:`` block states. *extrapolate* serves a
    window above *native*, up to *max*, with no scaling."""

    native: int | None = None
    max: int | None = None
    scaling: Mapping[str, ParamValue] = field(default_factory=dict)
    extrapolate: bool = False


#: How a window serves a task: within native, or above it scaled or unscaled.
type WindowMethod = Literal["native", "scaling", "extrapolate"]


@dataclass(frozen=True, slots=True)
class ServedWindow:
    """The window a task's plan serves; *native* and *max* as known."""

    group: str
    window: int | None
    method: WindowMethod = "native"
    native: int | None = None
    max: int | None = None

    def record(self) -> dict[str, JSONValue]:
        """``runs[].serving.context`` and ``--dry-run``'s ``contexts``."""
        out: dict[str, JSONValue] = {"window": self.window, "method": self.method}
        if self.native is not None:
            out["native"] = self.native
        if self.max is not None:
            out["max"] = self.max
        return out


def served_contexts(
    windows: Mapping[str, ServedWindow],
) -> dict[str, dict[str, JSONValue]]:
    """Each task's :meth:`ServedWindow.record`, for a known window only."""
    return {
        task: served.record()
        for task, served in windows.items()
        if served.window is not None
    }


def _window_method(
    plan: DeploymentPlan, window: int | None, native: int | None
) -> WindowMethod:
    """How *plan* serves *window*: above *native*, scaled when it carries a
    model override (``inference.numerics.model_overrides``), else unscaled."""
    if window is None or native is None or window <= native:
        return "native"
    scaled = any(
        assignment.engine_params.get(key)
        for assignment in plan.assignments
        for key in NUMERICS_PARAMS["model_overrides"]
    )
    return "scaling" if scaled else "extrapolate"


@dataclass(frozen=True)
class ScoringHeadroom:
    """The memory reserved on one engine for the tasks that score input.

    *params* maps each changed engine parameter (``<role>.<param>`` on a plan
    with several roles) to its value before (``None``: unset) and after.
    *prefill_tokens* and *reserve_mib* are the largest role's, ``None`` when
    the reserve could not be sized; *reason* then says why.
    """

    tasks: tuple[str, ...]
    reason: str
    prefill_tokens: int | None = None
    reserve_mib: int | None = None
    params: Mapping[str, tuple[ParamValue | None, ParamValue]] = field(
        default_factory=dict
    )

    def to_json(self) -> dict[str, object]:
        return {
            "tasks": list(self.tasks),
            "prefill_tokens": self.prefill_tokens,
            "reserve_mib": self.reserve_mib,
            "params": {
                key: {"recipe": before, "served": after}
                for key, (before, after) in self.params.items()
            },
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ServingGroup:
    """Engines launched together, and the tasks they serve.

    *plans* holds one plan per served root model; *launches* are the roots
    some task of this group runs on. The default group also holds every task
    a model ``sieval run`` does not serve. *headroom* is the input-scoring
    reserve of each root some task of this group scores input on.
    """

    key: str
    plans: Mapping[str, DeploymentPlan]
    tasks: tuple[str, ...]
    windows: Mapping[str, ServedWindow]
    launches: frozenset[str]
    headroom: Mapping[str, ScoringHeadroom] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionServing:
    """The serving group one session runs.

    *tasks* are the tasks it runs, ``None`` for all of them. *group* is its
    key, recorded in each served task's ``runs[].serving.group``. The plans go
    to *infer_plans_file*, so groups sharing a ``result_dir`` keep one each,
    with *recipes*: the recipe plans this group's changed plans started from
    (scaled, or given input-scoring headroom).

    *barriers* and *on_barrier* are the stage barriers the session waits at and
    the hook awaited at each (:mod:`sieval.core.runners.barriers`); *stop_after*
    replaces the config's ``runner_config.stop_after`` when set. *lifecycles*
    (the launched models') and *windows* (:func:`served_contexts`) are
    recorded in ``runs[].serving``.
    """

    tasks: frozenset[str] | None = None
    group: str | None = None
    checked_plan: tuple[Mapping[str, Any], str] | None = None
    infer_plans_file: str = "infer_plans.yaml"
    recipes: Mapping[str, Any] = field(default_factory=dict)
    barriers: tuple[str, ...] = ()
    on_barrier: BarrierHook | None = None
    stop_after: str | None = None
    lifecycles: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    windows: Mapping[str, Mapping[str, JSONValue]] = field(default_factory=dict)

    def runs(self, task_name: str) -> bool:
        return self.tasks is None or task_name in self.tasks


def parse_model_context(name: str, config: Mapping[str, Any]) -> ModelContext:
    """Validate a model's ``context:`` block."""
    raw = config.get("context")
    if raw is None:
        return ModelContext()
    if not isinstance(raw, Mapping):
        raise ValueError(f"Model '{name}' context must be a dictionary")
    unknown = sorted(set(raw) - {"native", "max", "scaling", "extrapolate"})
    if unknown:
        raise ValueError(
            f"Model '{name}' context has unknown key(s): {', '.join(unknown)}; "
            "expected native, max, scaling, extrapolate"
        )
    native = _positive_int(raw.get("native"), f"Model '{name}' context.native")
    maximum = _positive_int(raw.get("max"), f"Model '{name}' context.max")
    scaling = raw.get("scaling") or {}
    if not isinstance(scaling, Mapping) or any(
        not isinstance(value, str | int | float | bool) for value in scaling.values()
    ):
        raise ValueError(
            f"Model '{name}' context.scaling must map engine parameters to scalars"
        )
    if native is not None and maximum is not None and maximum < native:
        raise ValueError(
            f"Model '{name}' context.max ({maximum}) is below context.native ({native})"
        )
    extrapolate = raw.get("extrapolate", False)
    if not isinstance(extrapolate, bool):
        raise ValueError(f"Model '{name}' context.extrapolate must be true or false")
    if extrapolate and scaling:
        raise ValueError(
            f"Model '{name}' context.extrapolate serves the window unscaled, so it "
            "takes no context.scaling; state one or the other"
        )
    return ModelContext(
        native=native, max=maximum, scaling=dict(scaling), extrapolate=extrapolate
    )


def task_context_needs(config: Mapping[str, Any]) -> dict[str, ContextNeed]:
    """The context window each task needs, by task name.

    ``min_context`` is a floor. Elsewhere the stricter of a declared need and
    the effective ``max_tokens`` wins; a task with a declared output budget
    (``output_budget_for``) needs its ceiling plus reserve, but the budget
    sizes each request, so it never lowers the floor. A task with none is left
    out.
    """
    models = validate_named_config_map("models", config.get("models", {}))
    tasks = validate_named_config_map("tasks", config.get("tasks", {}))
    needs: dict[str, ContextNeed] = {}
    budgets = config_output_budgets(config)
    for task_name, (root, requirements) in config_task_candidates(config).items():
        task_config = tasks[task_name]
        override = _positive_int(
            task_config.get("min_context"), f"Task '{task_name}' min_context"
        )
        if override is not None:
            floor = override
        elif requirements.min_context is not None:
            floor = requirements.min_context
        else:
            floor = 0
        budget = budgets.get(task_name)
        if budget is not None:
            needs[task_name] = ContextNeed(
                root,
                max(budget.max_tokens + budget.reserve, floor),
                "max_tokens",
                budget,
                floor,
            )
            continue
        candidates: list[ContextNeed] = []
        if override is not None:
            needs[task_name] = ContextNeed(root, override, "min_context")
            continue
        if requirements.min_context is not None:
            candidates.append(ContextNeed(root, requirements.min_context, "requires"))
        max_tokens = _effective_max_tokens(task_name, task_config, models)
        if max_tokens is not None:
            candidates.append(ContextNeed(root, max_tokens, "max_tokens"))
        if candidates:
            needs[task_name] = max(candidates, key=_least_window)
    return needs


def _least_window(need: ContextNeed) -> int:
    """The smallest window that :func:`fits` *need*."""
    return need.tokens + 1 if need.source == "max_tokens" else need.tokens


def plan_window(plan: DeploymentPlan | Mapping[str, Any]) -> int | None:
    """The context window *plan* launches its engine with: the smallest across
    roles, since a prompt overflows on the first that refuses it. ``None`` when
    a role leaves it to the checkpoint's default."""
    if isinstance(plan, DeploymentPlan):
        params = [assignment.engine_params for assignment in plan.assignments]
    else:
        params = [
            assignment.get("engine_params") or {}
            if isinstance(assignment, Mapping)
            else {}
            for assignment in plan.get("assignments") or ()
        ]
    windows: list[int] = []
    for role in params:
        role_windows = [
            value
            for key, value in role.items()
            if key in CONTEXT_PARAMS.values()
            and isinstance(value, int)
            and not isinstance(value, bool)
        ]
        if not role_windows:
            return None
        windows.extend(role_windows)
    return min(windows) if windows else None


def served_window(
    plan: DeploymentPlan | Mapping[str, Any], native: int | None
) -> int | None:
    """The window *plan* serves: the one it sets, else the native one."""
    window = plan_window(plan)
    return window if window is not None else native


def check_context_fits(
    config: Mapping[str, Any],
    infer_plans: Mapping[str, Mapping[str, Any]] | None,
    tasks: frozenset[str] | None = None,
) -> list[str]:
    """Refuse a task its model's window does not :func:`fit <fits>`; return the
    prompt-room warnings (:func:`prompt_room_warnings`).

    A model ``sieval run`` serves is checked against its plan; an endpoint
    against its root model's ``context_limit``. A model whose window is unknown
    is not checked: an overflow then shows per sample, as before. *tasks*
    limits the check to the tasks a session runs.
    """
    shortfalls, warnings = _context_fits(config, infer_plans, tasks)
    if shortfalls:
        raise ServingShortfallError(
            "Tasks need a longer context window than their model provides:\n"
            + "\n".join(shortfalls)
        )
    return warnings


def prompt_room_warnings(
    config: Mapping[str, Any],
    infer_plans: Mapping[str, Mapping[str, Any]] | None,
    tasks: frozenset[str] | None,
    *,
    launched: bool,
) -> list[str]:
    """A warning per ``max_tokens`` task left under :data:`PROMPT_HEADROOM`
    tokens of prompt room, with no refusal: for the models *infer_plans* serves
    when *launched*, else for the endpoints."""
    return _context_fits(config, infer_plans, tasks, launched)[1]


def _context_fits(
    config: Mapping[str, Any],
    infer_plans: Mapping[str, Mapping[str, Any]] | None,
    tasks: frozenset[str] | None,
    launched: bool | None = None,
) -> tuple[list[str], list[str]]:
    """The shortfalls and the prompt-room warnings of :func:`check_context_fits`."""
    models = validate_named_config_map("models", config.get("models", {}))
    shortfalls: list[str] = []
    warnings: list[str] = []
    native_windows: dict[str, int | None] = {}
    for task_name, need in sorted(task_context_needs(config).items()):
        if tasks is not None and task_name not in tasks:
            continue
        root_config = models.get(need.root, {})
        plan = (infer_plans or {}).get(need.root)
        if launched is not None and launched != (plan is not None):
            continue
        if plan is not None:
            if need.root not in native_windows:
                declared = parse_model_context(need.root, root_config)
                native_windows[need.root] = declared.native or _checkpoint_window(
                    plan.get("checkpoint")
                )
            window = served_window(plan, native_windows[need.root])
            what = "serves"
        else:
            window = _positive_int(
                root_config.get("context_limit"), f"Model '{need.root}' context_limit"
            )
            what = "declares context_limit"
        budget = need.budget
        if window is None:
            if "token_budget" in config["tasks"][task_name]:
                shortfalls.append(
                    f"- task '{task_name}' token_budget needs a known served window"
                )
            continue
        if (
            isinstance(budget, TokenBudgetPolicy)
            and budget.max_total_tokens is not None
            and (
                budget.max_total_tokens < 2
                or (plan is None and root_config.get("engine") not in COUNTING_ENGINES)
            )
        ):
            shortfalls.append(
                f"- task '{task_name}' max_total_tokens needs room for a prompt "
                "and generation and an engine that counts prompts"
            )
            continue
        if budget is not None and budget.window is not None and budget.window > window:
            shortfalls.append(
                f"- task '{task_name}' sizes its output budget against a window of "
                f"{budget.window}; model '{need.root}' {what} {window}"
            )
            continue
        # A launched engine is SGLang or vLLM, which count a prompt; an
        # endpoint only when it states such an engine.
        sized = plan is not None or root_config.get("engine") in COUNTING_ENGINES
        if not fits(need, window, sized=sized):
            shortfalls.append(
                _shortfall(task_name, need, window, f"{what} {window}", sized=sized)
            )
            continue
        warning = _prompt_room_warning(task_name, need, window)
        if warning is not None:
            warnings.append(warning)
    return shortfalls, warnings


def task_budgets(
    config: Mapping[str, Any], windows: Mapping[str, int | None]
) -> dict[str, dict[str, JSONValue]]:
    """Each declared output budget of the tasks in *windows*, by task: its
    ceiling and reserve, the served *window*, and the ``largest`` budget a
    request can be sent there (``None`` when the window is unknown)."""
    budgets = config_output_budgets(config)
    out: dict[str, dict[str, JSONValue]] = {}
    for task, window in sorted(windows.items()):
        budget = budgets.get(task)
        if budget is None:
            continue
        out[task] = {
            **budget.to_json(),
            "window": window,
            "largest": budget.largest(window) if window is not None else None,
        }
    return out


def endpoint_windows(
    config: Mapping[str, Any],
    infer_plans: Mapping[str, Mapping[str, Any]] | None,
    tasks: frozenset[str] | None,
) -> dict[str, int | None]:
    """The ``context_limit`` of each task's endpoint root, for the tasks whose
    root none of *infer_plans* serves (*tasks* limits them)."""
    models = validate_named_config_map("models", config.get("models", {}))
    windows: dict[str, int | None] = {}
    for task, (root, _) in config_task_candidates(config).items():
        if tasks is not None and task not in tasks:
            continue
        if root in (infer_plans or {}):
            continue
        limit = models.get(root, {}).get("context_limit")
        windows[task] = (
            limit if isinstance(limit, int) and not isinstance(limit, bool) else None
        )
    return windows


def _prompt_room_warning(task: str, need: ContextNeed, window: int) -> str | None:
    # A sized budget leaves a prompt the room the window has; the dry-run
    # reports the largest budget a request gets instead (:func:`task_budgets`).
    if need.budget is not None or not _short_of_room(need, window):
        return None
    room = window - need.tokens
    return (
        f"task '{task}' leaves {room} tokens for the prompt at window {window}; "
        "longer prompts overflow per sample"
    )


def _short_of_room(need: ContextNeed, window: int) -> bool:
    return need.source == "max_tokens" and window - need.tokens < PROMPT_HEADROOM


def _scoring_plan(
    root: str,
    plan: DeploymentPlan,
    model: Mapping[str, Any],
    *,
    score: bool,
    breadth: int,
) -> DeploymentPlan:
    """Bind only the requested capabilities. A pinned conflict is a refusal."""
    engine = plan.backend
    infer = model.get("infer") or {}
    raw = infer.get("overrides") or {}
    pinned = {k.replace("-", "_"): v for k, v in raw.items()}
    rule = CACHE.get(engine)
    assignments = []
    for assignment in plan.assignments:
        params = dict(assignment.engine_params)
        if score and rule:
            if pinned.get(rule.disable, True) is not True or (
                engine == "vllm"
                and pinned.get("enable_prefix_caching", False) is not False
            ):
                raise ServingShortfallError(f"{root}: {rule.id}: {rule.remedy}")
            if engine == "vllm":
                params.pop("enable_prefix_caching", None)
            params[rule.disable] = True
        if engine == BREADTH.scope and breadth:
            limit = pinned.get(BREADTH.option, params.get(BREADTH.option))
            if limit is not None and type(limit) is not int:
                raise ServingShortfallError(f"{root}: {BREADTH.id}: invalid limit")
            if limit is None or (limit != -1 and limit < breadth):
                if BREADTH.option in pinned:
                    raise ServingShortfallError(
                        f"{root}: {BREADTH.id}: {BREADTH.remedy} ({breadth})"
                    )
                params[BREADTH.option] = breadth
        assignments.append(dataclasses.replace(assignment, engine_params=params))
    return dataclasses.replace(plan, assignments=tuple(assignments))


def plan_serving_groups(
    config: Mapping[str, Any],
    base_plans: Mapping[str, DeploymentPlan],
    gpu_memory_mib: int | None = None,
) -> list[ServingGroup]:
    """Group the tasks by the plan that serves them, the default group first.

    *base_plans* are the recipe plans by root model. A window chosen is a
    declared one (:func:`fits` decides): the recipe window; else native, also
    when the recipe window leaves a task short of prompt room; else
    ``context.max`` in the group ``<root>@<max>``. A pinned window is never
    raised. A plan that serves a task scoring input then reserves memory for
    its logits (:func:`reserve_scoring_headroom`, sized for *gpu_memory_mib*
    per GPU).
    Raises :class:`ServingShortfallError` naming every task no plan can serve.
    """
    models = validate_named_config_map("models", config.get("models", {}))
    tasks = validate_named_config_map("tasks", config.get("tasks", {}))
    needs = task_context_needs(config)
    candidates = config_task_candidates(config)

    served: dict[str, list[str]] = {root: [] for root in base_plans}
    for task_name in tasks:
        candidate = candidates.get(task_name)
        if candidate is not None and candidate[0] in served:
            served[candidate[0]].append(task_name)

    scoring = {task for task, (_, req) in candidates.items() if req.input_scoring}

    def with_headroom(
        root: str, plan: DeploymentPlan, group_tasks: Iterable[str]
    ) -> tuple[DeploymentPlan, ScoringHeadroom | None]:
        scored = tuple(task for task in group_tasks if task in scoring)
        if not scored:
            return plan, None
        return reserve_scoring_headroom(
            plan,
            scored,
            longest_prompt=_longest_prompt(scored, needs, plan_window(plan)),
            gpu_memory_mib=gpu_memory_mib,
            pinned=_pinned_params(models.get(root, {}), plan.backend),
        )

    default_plans: dict[str, DeploymentPlan] = {}
    default_headroom: dict[str, ScoringHeadroom] = {}
    windows: dict[str, ServedWindow] = {}
    scaled_groups: list[ServingGroup] = []
    shortfalls: list[str] = []
    launched: set[str] = set()

    def bind(root: str, plan: DeploymentPlan, tasks: list[str]) -> DeploymentPlan:
        width = max((candidates[t][1].min_top_logprobs or 0 for t in tasks), default=0)
        return _scoring_plan(
            root,
            plan,
            models.get(root, {}),
            score=any(t in scoring for t in tasks),
            breadth=width,
        )

    def partition(
        root: str, plan: DeploymentPlan, tasks: list[str], window: ServedWindow
    ) -> list[str]:
        # Partition inside each window, before scoring headroom. Otherwise
        # the generation group still pays the scoring group's memory cost.
        scored = [t for t in tasks if t in scoring]
        rule = CACHE.get(plan.backend)
        if (
            not rule
            or not scored
            or len(scored) == len(tasks)
            or all(a.engine_params.get(rule.disable) is True for a in plan.assignments)
        ):
            return tasks
        key = (
            root if window.group == DEFAULT_GROUP else window.group
        ) + "@input-scoring"
        scoped, room = with_headroom(root, bind(root, plan, scored), scored)
        served_at = dataclasses.replace(window, group=key)
        scaled_groups.append(
            ServingGroup(
                key,
                {root: scoped},
                tuple(scored),
                dict.fromkeys(scored, served_at),
                frozenset({root}),
                {root: room} if room else {},
            )
        )
        return [t for t in tasks if t not in scoring]

    for root, plan in base_plans.items():
        context = parse_model_context(root, models.get(root, {}))
        native = context.native or _checkpoint_window(plan.checkpoint)
        # A declared native window can differ from the checkpoint default.
        # Materialize it on every unspecified role before checking task fit
        # so the launch, inference identity and live binding agree.
        if (
            context.native is not None
            and (param := CONTEXT_PARAMS.get(plan.backend)) is not None
            and plan_window(plan) is None
        ):
            plan = dataclasses.replace(
                plan,
                assignments=tuple(
                    dataclasses.replace(
                        role,
                        engine_params={param: context.native, **role.engine_params},
                    )
                    for role in plan.assignments
                ),
            )
        window = served_window(plan, native)
        pinned = _explicit_window(root, models.get(root, {}), plan.backend)
        # A GPU recipe is a default, not permission for an unscaled SGLang
        # launch above the checkpoint limit. Partition against the same
        # window the default engine can actually start with.
        if (
            plan.backend == "sglang"
            and pinned is None
            and native is not None
            and window is not None
            and _window_method(plan, window, native) == "extrapolate"
        ):
            plan = with_window(plan, native, {})
            window = native
        raise_to_native = False
        scaled: list[str] = []
        for task_name in served[root]:
            need = needs.get(task_name)
            if need is None or window is None:
                continue
            if fits(need, window):
                if (
                    pinned is None
                    and native is not None
                    and window < native
                    and _short_of_room(need, window)
                ):
                    raise_to_native = True
                continue
            if pinned is not None:
                checked, limit = pinned[1], f"pins {pinned[0]}: {pinned[1]}"
            elif native is None:
                checked = window
                limit = (
                    f"serves {window} and has no known native window "
                    "(set context.native)"
                )
            elif fits(need, native):
                raise_to_native = True
                continue
            elif context.max is None:
                checked = native
                limit = f"supports at most its native {native} (no context.max)"
            elif not fits(need, context.max):
                checked = context.max
                limit = f"supports at most {context.max} (context.max)"
            elif context.extrapolate and plan.backend not in EXTRAPOLATE_BACKENDS:
                checked = native
                limit = (
                    f"is served by {plan.backend}, and context.extrapolate "
                    "is supported on sglang only"
                )
            elif not context.scaling and not context.extrapolate:
                hint = (
                    " (or extrapolate: true)"
                    if plan.backend in EXTRAPOLATE_BACKENDS
                    else ""
                )
                checked = native
                limit = (
                    f"needs scaling beyond its native {native}, but context "
                    f"has no scaling parameters{hint}"
                )
            else:
                scaled.append(task_name)
                continue
            shortfalls.append(_shortfall(task_name, need, checked, limit))

        default_plan = plan
        if raise_to_native:
            assert native is not None
            default_plan = with_window(plan, native, {})
        default_window = served_window(default_plan, native)
        stays = [task for task in served[root] if task not in scaled]
        stay_served = ServedWindow(
            DEFAULT_GROUP,
            default_window,
            _window_method(default_plan, default_window, native),
            native,
            context.max,
        )
        stays = partition(root, default_plan, stays, stay_served)
        default_plan, headroom = with_headroom(
            root, bind(root, default_plan, stays), stays
        )
        default_plans[root] = default_plan
        if headroom is not None:
            default_headroom[root] = headroom
        if stays or not scaled:
            launched.add(root)
        for task_name in stays:
            windows[task_name] = stay_served
        if scaled:
            assert context.max is not None  # scaled only after fits(need, max)
            key = f"{root}@{context.max}"
            scaled_served = ServedWindow(
                key,
                context.max,
                "extrapolate" if context.extrapolate else "scaling",
                native,
                context.max,
            )
            resized = with_window(plan, context.max, context.scaling)
            scaled = partition(root, resized, scaled, scaled_served)
            scaled_plan, headroom = with_headroom(
                root, bind(root, resized, scaled), scaled
            )
            scaled_groups.append(
                ServingGroup(
                    key,
                    {root: scaled_plan},
                    tuple(scaled),
                    dict.fromkeys(scaled, scaled_served),
                    frozenset({root}),
                    {root: headroom} if headroom is not None else {},
                )
            )
    if shortfalls:
        raise ServingShortfallError(
            "Tasks need a longer context window than their model can serve:\n"
            + "\n".join(shortfalls)
        )

    moved = {task for group in scaled_groups for task in group.tasks}
    default = ServingGroup(
        DEFAULT_GROUP,
        default_plans,
        tuple(task for task in tasks if task not in moved),
        windows,
        frozenset(launched),
        default_headroom,
    )
    return [default, *scaled_groups]


def reserve_scoring_headroom(
    plan: DeploymentPlan,
    tasks: tuple[str, ...],
    *,
    longest_prompt: int | None,
    gpu_memory_mib: int | None,
    pinned: frozenset[str] = frozenset(),
) -> tuple[DeploymentPlan, ScoringHeadroom]:
    """*plan* with GPU memory set aside for the logits input scoring computes.

    Per GPU (tensor parallelism gathers the full vocabulary on every rank)::

        row     = vocab_size * (dtype_bytes + SCORING_FP32_BYTES)
        budget  = SCORING_RESERVE_SHARE * gpu_bytes // row
        prefill = min(budget, longest_prompt, SCORING_MAX_PREFILL), up to a
                  SCORING_PREFILL_STEP, down again if that exceeds budget
        memory  = recipe_memory - prefill * row / gpu_bytes, floored to 0.01

    Each role keeps a smaller or pinned prefill cap, and its reserve follows
    that cap. A memory share pinned in *pinned* or left to the engine is not
    lowered. A missing fact (backend rule, vocabulary, GPU memory) leaves the
    plan as it is, and the reason says why.

    Raises :class:`ScoringHeadroomError` when a pinned cap's reserve exceeds
    the budget and the share would be lowered by it.
    """
    memory_key = MEMORY_PARAMS.get(plan.backend)
    prefill_key = PREFILL_PARAMS.get(plan.backend)
    if memory_key is None or prefill_key is None:
        return plan, ScoringHeadroom(
            tasks, f"unchanged: no headroom rule for backend {plan.backend!r}"
        )
    shape = logit_shape(plan.checkpoint)
    if shape is None:
        return plan, ScoringHeadroom(
            tasks, "unchanged: the checkpoint's vocab_size is unknown"
        )
    if gpu_memory_mib is None:
        return plan, ScoringHeadroom(tasks, "unchanged: the GPU memory is unknown")
    vocab, dtype_bytes = shape
    gpu_bytes = gpu_memory_mib * 2**20
    row = int(vocab * (dtype_bytes + SCORING_FP32_BYTES))
    budget = int(SCORING_RESERVE_SHARE * gpu_bytes) // row
    wanted = min(budget, longest_prompt or budget, SCORING_MAX_PREFILL)
    step = SCORING_PREFILL_STEP
    prefill = min(-(-wanted // step) * step, budget // step * step) or budget
    if prefill < 1:
        return plan, ScoringHeadroom(
            tasks, f"unchanged: one logit row of vocab {vocab} exceeds the budget"
        )

    def key(role: str, param: str) -> str:
        return param if len(plan.assignments) == 1 else f"{role}.{param}"

    params: dict[str, tuple[ParamValue | None, ParamValue]] = {}
    engines: list[dict[str, ParamValue]] = []
    caps: list[int] = []
    kept: set[str] = set()
    for assignment in plan.assignments:
        engine = dict(assignment.engine_params)
        cap = prefill
        current = _count(engine.get(prefill_key))
        if current is not None and (prefill_key in pinned or current <= prefill):
            cap = current
        else:
            engine[prefill_key] = prefill
            params[key(assignment.role, prefill_key)] = (current, prefill)
        memory = engine.get(memory_key)
        if memory_key in pinned:
            kept.add(f"{memory_key} kept: set by infer.overrides")
        elif isinstance(memory, bool) or not isinstance(memory, int | float):
            kept.add(f"{memory_key} left to the engine")
        elif cap > budget:
            raise ScoringHeadroomError(
                f"Input scoring by {', '.join(tasks)}: the {prefill_key} {cap} "
                f"pinned in infer.overrides needs {cap * row // 2**20} MiB per "
                f"GPU for its logits, over {SCORING_RESERVE_SHARE:.0%} of "
                f"{gpu_memory_mib} MiB. Pin {prefill_key} at most {budget}, "
                f"or pin {memory_key} as well."
            )
        else:
            lowered = math.floor(round((memory - cap * row / gpu_bytes) * 100, 6))
            if lowered / 100 < memory:
                engine[memory_key] = lowered / 100
                params[key(assignment.role, memory_key)] = (memory, lowered / 100)
        engines.append(engine)
        caps.append(cap)

    adjusted = dataclasses.replace(
        plan,
        assignments=tuple(
            dataclasses.replace(assignment, engine_params=engine)
            for assignment, engine in zip(plan.assignments, engines, strict=True)
        ),
    )
    prefill = max(caps)
    reserve = prefill * row
    reason = (
        f"input scoring by {', '.join(tasks)}: full-vocabulary logits of "
        f"{prefill} prefill tokens x {vocab} vocab x "
        f"({dtype_bytes:g}+{SCORING_FP32_BYTES}) B = {reserve // 2**20} MiB "
        f"per GPU, {reserve / gpu_bytes:.1%} of {gpu_memory_mib} MiB"
    )
    if kept:
        reason += "; " + "; ".join(sorted(kept))
    return adjusted, ScoringHeadroom(
        tasks, reason, prefill, reserve // 2**20, dict(sorted(params.items()))
    )


def _longest_prompt(
    tasks: Iterable[str], needs: Mapping[str, ContextNeed], window: int | None
) -> int | None:
    """The longest prompt *tasks* may score, as far as it is known: each one's
    context need at most *window*; ``None`` when a task's is unknown. A
    ``max_tokens`` need bounds nothing: scoring calls send their own."""
    bounds: list[int] = []
    for task in tasks:
        need = needs.get(task)
        tokens = need.tokens if need and need.source != "max_tokens" else None
        known = [v for v in (tokens, window) if v is not None]
        if not known:
            return None
        bounds.append(min(known))
    return max(bounds) if bounds else None


def _pinned_params(root_config: Mapping[str, Any], backend: str) -> frozenset[str]:
    """The headroom parameters a root model's ``infer.overrides`` sets, which
    the reserve keeps."""
    infer = root_config.get("infer")
    overrides = infer.get("overrides") if isinstance(infer, Mapping) else None
    if not isinstance(overrides, Mapping):
        return frozenset()
    spelled = {str(key).replace("-", "_") for key in overrides}
    keys = {MEMORY_PARAMS.get(backend), PREFILL_PARAMS.get(backend)}
    return frozenset(key for key in keys if key is not None and key in spelled)


def _count(value: object) -> int | None:
    """*value* when it is a positive integer, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def with_window(
    plan: DeploymentPlan, window: int, scaling: Mapping[str, ParamValue]
) -> DeploymentPlan:
    """*plan* serving *window*, with the *scaling* engine parameters."""
    key = CONTEXT_PARAMS[plan.backend]
    return dataclasses.replace(
        plan,
        assignments=tuple(
            dataclasses.replace(
                assignment,
                engine_params={
                    **assignment.engine_params,
                    **scaling,
                    key: window,
                },
            )
            for assignment in plan.assignments
        ),
    )


def _shortfall(
    task: str, need: ContextNeed, window: int, limit: str, *, sized: bool = True
) -> str:
    """One refused task: what :func:`fits` checked at *window*, and *limit*."""
    if need.budget is not None and need.floor and not need.floor <= window:
        checked = f"needs {need.floor} tokens ({_SOURCES['min_context']})"
    elif need.budget is not None:
        checked = (
            f"max_tokens {need.budget.max_tokens} with a reserve of "
            f"{need.budget.reserve} leaves no room for the prompt at window {window}"
        )
        if need.budget.reserve + 1 < window and not sized:
            checked += (
                ", and its endpoint states no engine that counts a prompt to "
                "size the budget against"
            )
    elif need.source == "max_tokens":
        checked = (
            f"max_tokens {need.tokens} leaves no room for the prompt at window {window}"
        )
    else:
        checked = f"needs {need.tokens} tokens ({_SOURCES[need.source]})"
    return f"- task '{task}' {checked}; model '{need.root}' {limit}"


_SOURCES: dict[str, str] = {
    "min_context": "its min_context",
    "requires": "declared by the task",
}


def _checkpoint_window(checkpoint: object) -> int | None:
    return native_context_window(checkpoint) if isinstance(checkpoint, str) else None


def _explicit_window(
    root: str, root_config: Mapping[str, Any], backend: str
) -> tuple[str, int] | None:
    """A window the user pinned, which the grouping never raises: an
    ``infer.overrides`` engine parameter, or a ``context_limit`` (which the
    session refuses unless the plan pins the same)."""
    infer = root_config.get("infer")
    overrides = infer.get("overrides") if isinstance(infer, Mapping) else None
    key = CONTEXT_PARAMS.get(backend)
    if isinstance(overrides, Mapping) and key is not None:
        for spelling in (key, key.replace("_", "-")):
            value = _positive_int(
                overrides.get(spelling), f"Model '{root}' infer.overrides.{spelling}"
            )
            if value is not None:
                return f"infer.overrides.{key}", value
    limit = root_config.get("context_limit")
    if isinstance(limit, int) and not isinstance(limit, bool):
        return "context_limit", limit
    return None


def _effective_max_tokens(
    task_name: str,
    task_config: Mapping[str, Any],
    models: Mapping[str, Mapping[str, Any]],
) -> int | None:
    """``max_tokens`` as the task's requests send it: its ``infer_args``, else
    the nearest model in its candidate's ``base:`` chain that sets it."""
    infer_args = task_config.get("infer_args")
    sources: list[Mapping[str, Any]] = []
    if isinstance(infer_args, Mapping):
        sources.append(infer_args)
    model_name = task_config.get("model")
    if model_name is None and len(models) == 1:
        model_name = next(iter(models))
    seen: set[str] = set()
    while isinstance(model_name, str) and model_name in models:
        if model_name in seen:
            break
        seen.add(model_name)
        args = models[model_name].get("args")
        if isinstance(args, Mapping):
            sources.append(args)
        model_name = models[model_name].get("base")
    for source in sources:
        for key in _MAX_TOKENS_KEYS:
            if source.get(key) is not None:
                return _positive_int(source[key], f"Task '{task_name}' {key}")
    return None


def _positive_int(value: object, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be a positive integer, got {value!r}")
    return value
