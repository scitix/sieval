"""Abstract base class for the five-stage evaluation pipeline.

AI-Generated Code - Claude Fable 5 (Anthropic)
"""

import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Protocol, cast

from sieval.core.datasets import (
    REPEAT_GROUP_COLUMN,
    Dataset,
    repeat_group_of,
    repeat_index_of,
)
from sieval.core.models import EvalSubject, Model, ModelOutput
from sieval.core.models.budget import OutputBudget, TokenBudgetPolicy
from sieval.core.models.requirements import (
    RequirementContext,
    TaskModelRequirement,
    TaskRequirements,
)
from sieval.core.types import JSONValue

from .context import TaskContext, TaskStageOutput
from .metrics import ProblemGrouping


class _RuntimeBindingView(Protocol):
    dialect_id: str
    available_capabilities: frozenset[str]
    capability_minimums: Mapping[str, Mapping[str, JSONValue]]


class _RuntimeModelView(Protocol):
    dialect_id: str
    runtime_plan: _RuntimeBindingView | None


def _dialect_input_shape(dialect_id: str) -> tuple[frozenset[str], frozenset[str]]:
    from sieval.core.models.dialect_registry import get_dialect_spec

    spec = get_dialect_spec(dialect_id)
    return frozenset(spec.input_kinds), frozenset(spec.input_modalities)


def _required_capabilities(requires: TaskRequirements) -> frozenset[str]:
    capabilities: set[str] = set()
    if requires.input_scoring:
        capabilities.add("input_scoring")
    if requires.sampled_logprobs:
        capabilities.add("sampled_logprobs")
    if requires.min_top_logprobs is not None:
        capabilities.add("top_logprobs")
    if requires.function_tools:
        capabilities.add("function_tools")
    return frozenset(capabilities)


def _validate_runtime_capabilities(
    task_name: str,
    requires: TaskRequirements,
    runtime_plan: _RuntimeBindingView,
) -> None:
    missing = _required_capabilities(requires) - runtime_plan.available_capabilities
    if missing:
        raise ValueError(
            f"{task_name} requires unavailable runtime capabilities: "
            + ", ".join(sorted(missing))
        )


def _validate_descriptor_capabilities(
    task_name: str,
    requires: TaskRequirements,
    dialect_id: str,
) -> None:
    required = _required_capabilities(requires)
    if not required:
        return
    from sieval.core.models.capabilities import Supported
    from sieval.core.models.dialect_registry import capability_decisions_for

    decisions = capability_decisions_for(dialect_id)
    available = frozenset(
        key for key, decision in decisions.items() if isinstance(decision, Supported)
    )
    missing = required - available
    if missing:
        raise ValueError(
            f"{task_name} requires unsupported dialect capabilities: "
            + ", ".join(sorted(missing))
        )


class Task[
    TRawSample,
    TPreprocessed,
    TInferred,
    TPostprocessed,
    TFeedback,
    TReport,
](ABC):
    """User-facing interface for a five-stage evaluation pipeline.

    A Task defines the logic for each stage of the pipeline:
    **preprocess** -> **infer** -> **postprocess** -> **feedback** -> **report**.
    The runner drives execution; the Task only provides per-stage logic.

    Type Parameters:
        TRawSample: Raw sample type from the dataset.
        TPreprocessed: Output of :meth:`preprocess`.
        TInferred: Output of :meth:`infer`.
        TPostprocessed: Output of :meth:`postprocess`.
        TFeedback: Payload returned by :meth:`feedback`.
        TReport: Shape returned by :meth:`report`.
            Must be :data:`~sieval.core.types.JSONValue`-compatible
            (the runner serializes it via ``obj_to_dict``).
            Ideally this would be expressed as ``TReport: JSONValue``,
            but Python 3.12 does not support type-alias bounds on
            PEP 695 generics.

    Class Attributes:
        model_type: Declares the required model kind (``"chat"`` or ``"gen"``).
            ``None`` means no specific requirement (defaults to ``"chat"`` in
            *cli/session*).
        requires_model: Whether SiEval must bind and validate a candidate
            :class:`Model`. Set this to ``False`` only when the task provides an
            independent :attr:`subject` and performs inference itself.
        tags: Free-form tag set describing the task (e.g. ``{"gen", "zero_shot"}``).
            Used by the anomaly-detection framework to decide which rules apply.
        requires: Provider-neutral input and scoring semantics required from the
            candidate model. The decorator projects legacy ``model_type`` onto
            its input kind while preserving schema-version-1 metadata.
        services: Processes the task calls besides models, by name from
            :data:`~sieval.core.tasks.services.SERVICE_ENDPOINT_ENV`, such as
            ``{"code-eval"}``. The CLI starts each one whose endpoint is unset.
        context_overflow: What a prompt the model under test refuses as longer
            than its context window is. ``"score"`` (the default, and most
            benchmarks' convention): the call returns one empty text per
            rollout finishing with ``context_overflow``, graded as the blank
            answer it is and flagged by the ``context_overflow`` anomaly rule.
            ``"fail"``: the sample fails as ``context_overflow``, which no
            resume retries. In the task's source, so the grader identity
            covers it. Under ``"score"``, a refusal that escapes ``infer``
            makes the runner call ``infer`` a second time for that sample,
            with the model calls the first run made answered from it rather
            than sent again; anything else ``infer`` does (a service call, a
            file it writes) runs twice, so keep it free of such side effects.
        python_requires: Third-party Python packages the task needs, as
            ``{import name: PEP 508 requirement}``, such as
            ``{"rdkit": "rdkit>=2023.9"}``. ``sieval run`` and ``sieval eval``
            refuse a run missing one before any engine starts; override
            :meth:`python_requires_for` when the need depends on the task's
            arguments. Never raise
            :class:`~sieval.core.tasks.consts.NonRetriableSampleError` for a
            missing package: a resume would not regrade the sample.
    """

    model_type: ClassVar[Literal["chat", "gen"] | None] = None
    requires_model: ClassVar[bool] = True
    tags: ClassVar[AbstractSet[str]] = frozenset()  # override in subclasses
    requires: ClassVar[TaskRequirements] = TaskRequirements()
    services: ClassVar[AbstractSet[str]] = frozenset()
    context_overflow: ClassVar[Literal["score", "fail"]] = "score"
    python_requires: ClassVar[Mapping[str, str]] = MappingProxyType({})

    #: Opt in only for deterministic, offline preprocess and infer. All external
    #: work must go through agenerate / alogprobs on the candidate or a declared role.
    #: Resume planning may execute both methods with model sends disabled.
    replay_infer: ClassVar[bool] = False
    #: Additional judge roles used during inference, in request order.
    replay_infer_roles: ClassVar[tuple[str, ...]] = ()
    #: Historical runs made exactly one chat call and passed
    #: pre["prompt"] or the message list itself verbatim.
    legacy_chat_prompt: ClassVar[bool] = False
    #: Postprocess depends only on inference output and tracked settings.
    #: No raw sample, prompt, reference, or other context is read.
    postprocess_from_inference: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A promise covers the implementation that declared it. Reconfirm it
        # when replacing a method, including via a mixin.
        for flag, methods in (
            ("replay_infer", ("preprocess", "infer")),
            ("legacy_chat_prompt", ("preprocess", "infer")),
            ("postprocess_from_inference", ("postprocess",)),
        ):
            if flag in vars(cls) or not getattr(cls, flag):
                continue
            owner = next(base for base in cls.__mro__[1:] if flag in vars(base))
            if any(getattr(cls, m) is not getattr(owner, m) for m in methods):
                setattr(cls, flag, False)

    def __init__(
        self,
        dataset: Dataset[TRawSample],
        model: Model | None,
        name: str | None = None,
    ):
        self._dataset = dataset
        self._model = model
        self._name = name

        if not isinstance(self.requires_model, bool):
            raise TypeError(f"{type(self).__name__}.requires_model must be a boolean")
        if self.requires_model and model is None:
            raise ValueError(
                f"{type(self).__name__} requires a Model; pass one explicitly"
            )
        if not self.requires_model and model is not None:
            raise ValueError(
                f"{type(self).__name__} declares requires_model=False and cannot "
                "receive a Model"
            )
        self._validate_model_requirements()

    @classmethod
    def model_requirements_for(
        cls, context: RequirementContext
    ) -> tuple[TaskModelRequirement, ...]:
        """Attach this task's candidate requirements to its normalized binding."""

        return cls._bind_model_requirements(context, cls.requires)

    @classmethod
    def python_requires_for(cls, context: RequirementContext) -> Mapping[str, str]:
        """The Python packages this configured task needs, before it runs.

        Defaults to :attr:`python_requires`. Override to add what the task's
        arguments or dataset configuration in *context* call for.
        """

        return cls.python_requires

    @classmethod
    def output_budget_for(
        cls, context: RequirementContext
    ) -> OutputBudget | TokenBudgetPolicy | None:
        """The output budget this configured task asks its model with, if any.

        Return an :class:`~sieval.core.models.budget.OutputBudget` when the
        task sends a ``max_tokens`` ceiling it keeps in its own arguments
        (*context*'s ``task_args``) rather than in ``infer_args``. SiEval then
        sizes each request of the model under test to
        ``min(ceiling, served window - prompt tokens - reserve)``, records every
        request the window cut, fails a refusal of a prompt that fit as
        ``budget_overflow``, and checks the ceiling against the served window
        before the run. The budget is part of the inference identity and of
        ``request_key``. The task keeps sending its ceiling; it no longer sizes
        against a window of its own. Defaults to ``None``: nothing is sized.
        """

        return None

    @classmethod
    def _bind_model_requirements(
        cls,
        context: RequirementContext,
        requires: TaskRequirements,
    ) -> tuple[TaskModelRequirement, ...]:
        if not isinstance(context, RequirementContext):
            raise TypeError("context must be a RequirementContext")
        if not cls.requires_model:
            return ()

        bindings = context.model_bindings
        if not bindings:
            raise ValueError(f"{cls.__name__} requires one candidate model binding")
        if len(bindings) == 1:
            role = next(iter(bindings))
        else:
            has_candidate = "candidate" in bindings
            has_model_alias = "model" in bindings
            if has_candidate and has_model_alias:
                raise ValueError(
                    "ambiguous candidate binding: both 'candidate' and legacy "
                    "'model' roles are present"
                )
            if has_candidate:
                role = "candidate"
            elif has_model_alias:
                role = "model"
            else:
                raise ValueError(
                    "multiple model bindings require an explicit 'candidate' role"
                )

        return cls._bind_role_requirement(context, role, requires)

    @classmethod
    def _bind_role_requirement(
        cls,
        context: RequirementContext,
        role: str,
        requires: TaskRequirements,
    ) -> tuple[TaskModelRequirement, ...]:
        """Attach one explicit model role to a task requirement projection."""

        if not isinstance(context, RequirementContext):
            raise TypeError("context must be a RequirementContext")
        if not isinstance(role, str) or not role:
            raise TypeError("role must be a non-empty string")
        try:
            binding = context.model_bindings[role]
        except KeyError as exc:
            article = "an" if role[0].lower() in "aeiou" else "a"
            raise ValueError(
                f"{cls.__name__} requires {article} {role!r} model binding"
            ) from exc
        meta = cls.__dict__.get("_sieval_task_meta")
        source_task = getattr(meta, "name", cls.__name__)
        return (
            TaskModelRequirement(
                role=role,
                binding=binding,
                requires=requires,
                source_task=source_task,
            ),
        )

    @classmethod
    def _resolve_role_model[T](
        cls,
        role: str,
        configured: T,
        models_by_role: Mapping[str, Model] | None,
        *,
        build: Callable[[T], Model],
    ) -> Model:
        """Resolve one auxiliary model role to the Model the task will call.

        ``models_by_role`` is the pooled path a YAML run takes; otherwise
        ``build`` turns ``configured`` into the Model, so each task keeps its
        own "you must supply one" message. Supplying both is an error rather
        than a precedence question: silently preferring either would let a run
        score against a model the config did not name.
        """

        if models_by_role is not None:
            if configured is not None:
                raise ValueError(f"{role} and models_by_role cannot both be supplied")
            try:
                return models_by_role[role]
            except KeyError as exc:
                raise ValueError(
                    f"models_by_role is missing the {role!r} model"
                ) from exc
        return build(configured)

    @classmethod
    def _bind_top_logprobs_requirements(
        cls,
        context: RequirementContext,
        *,
        default: int,
        floor: int = 1,
    ) -> tuple[TaskModelRequirement, ...]:
        """Bind a CLP task's configured request breadth from normalized args."""

        if not isinstance(context, RequirementContext):
            raise TypeError("context must be a RequirementContext")
        raw = context.task_args.get("logprobs", default)
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError("task_args.logprobs must be an integer")
        if raw < 1:
            raise ValueError("task_args.logprobs must be >= 1")
        minimum = max(raw, floor)
        requires = replace(cls.requires, min_top_logprobs=minimum)
        return cls._bind_model_requirements(context, requires)

    def _validate_model_requirements(self) -> None:
        """Validate this task against the model's bound dialect and runtime plan."""

        requires = self.requires
        if not isinstance(requires, TaskRequirements):
            raise TypeError(f"{type(self).__name__}.requires must be TaskRequirements")

        if not self.requires_model:
            return

        if self._model is None:
            raise RuntimeError("a required model was not initialized")
        view = cast("_RuntimeModelView", self._model)
        dialect_id = getattr(view, "dialect_id", None)
        if not isinstance(dialect_id, str) or not dialect_id:
            raise TypeError(
                f"{type(self).__name__} requires a model with a bound dialect_id"
            )
        runtime_plan = getattr(view, "runtime_plan", None)
        if runtime_plan is not None and runtime_plan.dialect_id != dialect_id:
            raise ValueError(
                "model runtime plan dialect does not match model.dialect_id: "
                f"{runtime_plan.dialect_id!r} != {dialect_id!r}"
            )

        input_kinds, modalities = _dialect_input_shape(dialect_id)
        if requires.input is not None and requires.input.value not in input_kinds:
            raise TypeError(
                f"{type(self).__name__} requires input={requires.input.value!r}, "
                f"but dialect {dialect_id!r} accepts {sorted(input_kinds)}"
            )
        requested_modalities = {item.value for item in requires.input_modalities}
        unsupported_modalities = requested_modalities - modalities
        if unsupported_modalities:
            raise TypeError(
                f"{type(self).__name__} requires unsupported input modalities "
                f"{sorted(unsupported_modalities)} for dialect {dialect_id!r}"
            )

        if runtime_plan is not None:
            _validate_runtime_capabilities(type(self).__name__, requires, runtime_plan)
        else:
            _validate_descriptor_capabilities(type(self).__name__, requires, dialect_id)

    @property
    def dataset(self) -> Dataset[TRawSample]:
        return self._dataset

    @property
    def model(self) -> Model:
        if self._model is None:
            raise AttributeError(
                f"{type(self).__name__} declares no model; use task.subject"
            )
        return self._model

    @property
    def subject(self) -> EvalSubject:
        """The system measured by this task; existing tasks use their Model."""

        if self._model is None:
            raise NotImplementedError(
                f"{type(self).__name__} must provide subject when requires_model=False"
            )
        return self.model

    @property
    def name(self) -> str:
        """Filesystem-safe task name, derived from *name* or the class name."""
        task_name = self._name or self.__class__.__name__ or "task"
        # Sanitize for filesystem safety
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", task_name).strip("._-") or "task"
        return safe_name

    n_shot: int = 0
    """Few-shot exemplars this task renders — what ``meta.json`` records.

    Seeded on the class by ``@sieval_task(n_shot=...)``, so a task with no
    shot-count knob is already correct and needs no code of its own. A task
    whose constructor takes one assigns ``self.n_shot`` in ``__init__``, which
    shadows the class value for that instance: the catalog says what the task
    advertises, a run directory says what the run did. ``"n_shot" in
    task.__dict__`` distinguishes the two after the fact.

    Deliberately a plain class attribute rather than a ``ClassVar`` like
    :attr:`model_type` / :attr:`tags`: those are never set per instance, while
    this is the one field a run can change — annotating it ``ClassVar`` would
    make the shadowing assignment a type error.
    """

    def inference_args(self) -> Mapping[str, JSONValue]:
        """Task arguments that change what the model is asked, for ``meta.json``.

        Part of the inference identity, beside the model's own resolved request
        arguments. The default reports ``n``, the rollout count every sampling
        task keeps as ``self._n``, and the call-time ``stop`` and ``logprobs``
        a task keeps as ``self._stop`` and ``self._logprobs``. Override it in a
        task with another argument that reaches the request.
        """
        args: dict[str, JSONValue] = {}
        n = getattr(self, "_n", None)
        if isinstance(n, int) and not isinstance(n, bool):
            args["n"] = n
        # Call-time request arguments the k-shot base and CLP tasks hold.
        stop = getattr(self, "_stop", None)
        if isinstance(stop, (list, tuple)) and all(isinstance(s, str) for s in stop):
            args["stop"] = list(stop)
        logprobs = getattr(self, "_logprobs", None)
        if isinstance(logprobs, int) and not isinstance(logprobs, bool):
            args["logprobs"] = logprobs
        return args

    def applied_request_args(self) -> Mapping[str, JSONValue]:
        """Call-time overrides included in the cross-model request key.

        A resume also checks this key, even if only ``infer`` reads the
        override. The default reports a task-held integer ``_max_tokens``.
        Declare additional request parameters in :meth:`inference_args`.
        """
        args: dict[str, JSONValue] = {}
        max_tokens = getattr(self, "_max_tokens", None)
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
            args["max_tokens"] = max_tokens
        return args

    #: Constructor parameters :meth:`grader_args` never reports: the inputs every
    #: task takes, the pooled role models (each judge is identified on its own),
    #: and pure scheduling. A task adds its own arguments that cannot change a
    #: verdict: ``Task.GRADER_ARGS_EXCLUDED | {"workers"}``. Every other
    #: constructor argument counts, and a change to it regrades.
    GRADER_ARGS_EXCLUDED: ClassVar[frozenset[str]] = frozenset(
        {"self", "dataset", "model", "name", "models_by_role", "max_concurrency"}
    )

    def grader_args(self) -> Mapping[str, JSONValue]:
        """Task arguments that change how answers are graded, for ``meta.json``.

        Part of the grader identity, read after :meth:`setup`. The default reads
        each constructor parameter of the task's classes back as
        ``self._<name>`` or ``self.<name>``, leaving out
        :attr:`GRADER_ARGS_EXCLUDED`, :meth:`inference_args`, :class:`Model`
        values (judges are identified by :meth:`judge_models`) and anything not
        JSON. Override it when a task keeps an argument under another name.
        """
        excluded = set(self.GRADER_ARGS_EXCLUDED) | set(self.inference_args())
        names: list[str] = []
        for klass in type(self).__mro__:
            init = klass.__dict__.get("__init__")
            if init is None or klass is object:
                continue
            try:
                params = inspect.signature(init).parameters.values()
            except (TypeError, ValueError):
                continue
            for param in params:
                if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue
                if param.name not in excluded and param.name not in names:
                    names.append(param.name)
        missing = object()
        args: dict[str, JSONValue] = {}
        for name in sorted(names):
            value = getattr(self, f"_{name}", missing)
            if value is missing:
                value = getattr(self, name, missing)
            if value is missing or callable(value) or isinstance(value, Model):
                continue
            if _json_encodable(value):
                args[name] = cast(JSONValue, value)
        return args

    def inference_outputs(self, result: TInferred) -> list[ModelOutput]:
        """Return the unmodified responses in call order, or [] without evidence.

        Tasks storing a compact representation may restore it here. Both live
        and restored responses must match digests taken at the model boundary.
        """
        value = result.responses if isinstance(result, TaskStageOutput) else result
        if isinstance(value, ModelOutput):
            return [value]
        if isinstance(value, list) and all(isinstance(v, ModelOutput) for v in value):
            return cast(list[ModelOutput], value)
        return []

    def judge_models(self) -> Mapping[str, Model]:
        """The models this task calls while grading, by role, for ``meta.json``.

        The default finds every :class:`Model` the instance holds other than the
        model under test, named by its attribute without leading underscores --
        ``self._grader`` is role ``grader``. That covers a judge resolved through
        :meth:`_resolve_role_model` with no code in the task. Override it when a
        task keeps a judge somewhere else.
        """
        return {
            name.lstrip("_"): value
            for name, value in sorted(vars(self).items())
            if isinstance(value, Model) and value is not self._model
        }

    def judge_prompts(self) -> Mapping[str, JSONValue]:
        """Each judge's prompt template by role, for ``meta.json``.

        Empty by default: a template written in the task's code is already in the
        grader identity's module digests. A task whose template is a constant
        returns it here so the judge entry carries its digest; a template that
        comes from the sample is covered by the data identity instead.
        """
        return {}

    def make_context(
        self, sample_id: str | int, raw: TRawSample | None = None
    ) -> TaskContext[TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback]:
        """Create a :class:`TaskContext` for *sample_id*.

        If *raw* is ``None`` and *sample_id* is a valid integer index into
        the dataset's test set, the raw sample is fetched on demand.

        A ``repeat_index`` column left by :meth:`~sieval.core.datasets.Dataset.repeat`
        is read onto the context here — every context is built through this method, so
        no task opts in and a resume re-derives the same value from the same row. The
        runner's resume backfill stamps it too, through the same
        :func:`~sieval.core.datasets.repeat_index_of`.
        """
        # If raw not supplied and integer index available, attempt lazy fetch
        if (
            raw is None
            and isinstance(sample_id, int)
            and self._dataset.test_set
            and 0 <= sample_id < len(self._dataset.test_set)
        ):
            raw = cast(TRawSample, self._dataset.test_set[sample_id])
        return TaskContext(sample_id, raw, repeat_index=repeat_index_of(raw))

    def problem_groups(self, finals: Sequence[TaskContext]) -> ProblemGrouping | None:
        """Which problem each of *finals* belongs to, or ``None`` if each is its own.

        The clustering unit for an interval on this task's headline. ``None`` means
        no collapsing is needed -- the ordinary case, where one sample is one
        problem.

        Read off the LIVE DATASET, because a context carries the wrong half of the
        answer: ``repeat_index`` says WHICH COPY a sample is, and grouping needs
        WHICH PROBLEM -- every problem has a copy 0. Only the row holds
        :data:`~sieval.core.datasets.REPEAT_GROUP_COLUMN`.

        ``sample_id`` indexes the post-transform test set, so this resolves
        identically fresh and resumed: a resume rebuilds every context through
        :meth:`make_context`, off the same index.

        Override this in a task whose clustering comes from somewhere other than
        ``Dataset.repeat``. There is exactly one grouping per task and the task owns
        it, so core and a task cannot both collapse the same samples. A task
        publishing metrics on two different axes -- a per-version rate beside a
        per-problem one -- must say per metric which axis its interval belongs to.

        Raises:
            ValueError: if the split is repeated but a sample cannot be placed in
                it. Silence here is the failure that cannot be seen in the report.
        """
        test_set = self._dataset.test_set
        if not test_set or REPEAT_GROUP_COLUMN not in test_set.column_names:
            return None
        keys: list[Hashable] = []
        for final in finals:
            sample_id = final.sample_id
            group = (
                repeat_group_of(test_set[sample_id])
                if isinstance(sample_id, int) and 0 <= sample_id < len(test_set)
                else None
            )
            if group is None:
                raise ValueError(
                    f"sample {sample_id!r} cannot be grouped: this split carries a "
                    f"{REPEAT_GROUP_COLUMN!r} column, so every judged sample must "
                    f"resolve to one of its rows. Leaving it ungrouped would treat "
                    f"the copies of one problem as independent problems and narrow "
                    f"every interval."
                )
            keys.append(group)
        return ProblemGrouping(keys, len(set(test_set[REPEAT_GROUP_COLUMN])))

    @abstractmethod
    async def preprocess(
        self,
        raw: TRawSample,
        ctx: TaskContext[
            TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback
        ],
    ) -> TPreprocessed:
        """Transform a raw sample into the format expected by :meth:`infer`."""
        ...

    @abstractmethod
    async def infer(
        self,
        pre: TPreprocessed,
        ctx: TaskContext[
            TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback
        ],
    ) -> TInferred:
        """Run model inference on a preprocessed sample."""
        ...

    @abstractmethod
    async def postprocess(
        self,
        inf: TInferred,
        ctx: TaskContext[
            TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback
        ],
    ) -> TPostprocessed:
        """Extract or normalize the inference output for evaluation."""
        ...

    @abstractmethod
    async def feedback(
        self,
        post: TPostprocessed,
        ctx: TaskContext[
            TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback
        ],
    ) -> tuple[bool, TFeedback]:
        """Evaluate a postprocessed result and decide whether to finalize.

        Returns:
            A ``(finalize, payload)`` tuple.  When *finalize* is ``True`` the
            sample transitions to FINAL; when ``False`` the runner may iterate.
        """
        ...

    @abstractmethod
    async def report(
        self,
        finals: list[
            TaskContext[TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback]
        ],
        fails: list[
            TaskContext[TRawSample, TPreprocessed, TInferred, TPostprocessed, TFeedback]
        ],
    ) -> TReport:
        """Aggregate finalized and failed contexts into a task-level report."""
        ...

    async def setup(self) -> None:
        """Lifecycle hook called before execution begins (no-op by default)."""
        return

    async def shutdown(self) -> None:
        """Lifecycle hook called after execution ends (no-op by default)."""
        return


def _json_encodable(value: object) -> bool:
    """Whether *value* is plain JSON: what a grader argument may be recorded as."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_json_encodable(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_encodable(v) for k, v in value.items())
    return False
