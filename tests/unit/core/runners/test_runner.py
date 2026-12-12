"""
End-to-end tests: mock Task/Dataset/Model → TaskRunner → report.

AI-Generated Code - Claude Opus 4.6 (Anthropic)
"""

from dataclasses import replace
from pathlib import Path
from typing import TypedDict
from unittest.mock import AsyncMock, MagicMock

import anyio
import httpx
import openai
import orjson
import pytest
from loguru import logger

from sieval import __version__
from sieval.core.datasets.meta import (
    DATASET_REGISTRY,
    SAMPLE_TO_DATASET,
    Category,
    DatasetMeta,
    Level1Category,
)
from sieval.core.models import ModelOutput, ModelProvenance
from sieval.core.runners.resume_gate import ResumeVersionError
from sieval.core.runners.runner import (
    ResultDirExistsError,
    TaskRunner,
    UnreadableIntervalError,
    _failed_by,
    gate_resume_version,
    read_run_version,
    run_started,
)
from sieval.core.tasks.anomaly import get_rules_hash
from sieval.core.tasks.concurrency import compute_stream_buffer_capacity
from sieval.core.tasks.consts import (
    ERROR_REASONS_NON_RETRIABLE,
    NON_RETRIABLE_REASON,
    NonRetriableSampleError,
    TaskAction,
    TaskStage,
)
from sieval.core.tasks.context import TaskContext, TaskStageOutput
from sieval.core.tasks.loader import TaskLoader
from sieval.core.tasks.meta import (
    _TASK_CLASSES,
    TASK_REGISTRY,
    EvalMode,
    sieval_task,
)
from sieval.core.tasks.requests import TaskRequestLog
from sieval.core.tasks.run_meta import RESULT_SCHEMA_VERSION
from sieval.core.tasks.task import Task
from sieval.core.utils import logging as logging_mod
from tests.conftest import (
    MockAlwaysFailModel,
    MockChatModel,
    MockCountingChatModel,
    MockDataset,
    make_config,
    prompt_of,
)

# ===================================================================
# Default samples & answers for the 3-sample happy-path dataset
# ===================================================================
DEFAULT_ANSWERS = {"What is 1+1?": "2", "What is 2+3?": "5", "What is 10-7?": "3"}


# ===================================================================
# Task definitions (test-specific)
# ===================================================================
class MockTask(Task):
    model_type = "chat"

    async def preprocess(self, raw, ctx):
        return raw["question"]

    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre)

    async def postprocess(self, inf, ctx):
        return inf.texts[0].strip()

    async def feedback(self, post, ctx):
        correct = post == ctx.raw_sample["answer"]
        return True, {"correct": correct, "predicted": post}

    async def report(self, finals, fails):
        total = len(finals) + len(fails)
        correct = sum(
            1 for f in finals if f.feedback_result and f.feedback_result["correct"]
        )
        return {"accuracy": correct / total if total else 0.0, "total": total}


class MockIterativeTask(Task):
    """Task that requires multiple iterations before finalizing."""

    model_type = "chat"

    async def preprocess(self, raw, ctx):
        return raw["question"]

    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre)

    async def postprocess(self, inf, ctx):
        return inf.texts[0].strip()

    async def feedback(self, post, ctx):
        # Finalize only after iteration 1 (i.e., needs 2 passes)
        finalize = ctx.iteration >= 1
        return finalize, {"iteration": ctx.iteration, "answer": post}

    async def report(self, finals, fails):
        return {
            "completed": len(finals),
            "failed": len(fails),
            "iterations": [f.iteration for f in finals],
        }


class MixedOutcomeTask(MockTask):
    """Task that fails preprocessing for selected samples."""

    async def preprocess(self, raw, ctx):
        if raw.get("raise_preprocess"):
            raise ValueError("forced preprocess failure")
        return await super().preprocess(raw, ctx)


class ListReportTask(MockTask):
    async def report(self, finals, fails):
        return ["not", "a", "dict"]


class NoneReportTask(MockTask):
    async def report(self, finals, fails):
        return None


class ProgressUpdateCall(TypedDict):
    sample_id: str | int
    current_hydrated_count: int
    failed: bool
    anomalies: set[str] | None


# ===================================================================
# A @sieval_task-decorated task, for the meta.json identity block
# ===================================================================
class _IdentitySample(TypedDict):
    question: str
    answer: str


class _IdentityStubDataset:
    """Registry stand-in for `MockDataset`.

    `@sieval_task` resolves the dataset FK from the task's *sample type*, not
    from the `Dataset` instance passed at construction, so the run can keep
    using the plain `MockDataset` while the FK resolves against this.
    """

    _sieval_dataset_meta = DatasetMeta(
        name="stub_identity_dataset",
        display_name="Stub Identity",
        description="stub",
        source=("hf:stub/stub",),
        categories=(Category(Level1Category.MATHEMATICS),),
    )


@pytest.fixture
def decorated_mock_task_cls():
    """A `MockTask` carrying real `@sieval_task` metadata.

    `MockTask` itself is declared as bare `class MockTask(Task)`, so
    `extract_sample_type` cannot resolve its dataset FK — the decoration
    target has to restate the generic. The class is built inside the fixture
    so the attached meta cannot leak into other tests.
    """
    SAMPLE_TO_DATASET[_IdentitySample] = _IdentityStubDataset
    DATASET_REGISTRY["stub_identity_dataset"] = (
        _IdentityStubDataset._sieval_dataset_meta
    )
    try:

        @sieval_task(
            name="e2e_identity_task",
            display_name="E2E Identity",
            description="decorated mock task",
            eval_mode=EvalMode.CLP,
            n_shot=2,
            tags=("english", "multiple-choice"),
            status="experimental",
        )
        class DecoratedMockTask(
            MockTask,
            Task[_IdentitySample, str, ModelOutput, str, tuple, dict],
        ):
            pass

        yield DecoratedMockTask
    finally:
        TASK_REGISTRY.pop("e2e_identity_task", None)
        _TASK_CLASSES.pop("e2e_identity_task", None)
        SAMPLE_TO_DATASET.pop(_IdentitySample, None)
        DATASET_REGISTRY.pop("stub_identity_dataset", None)


# ===================================================================
# Tests
# ===================================================================
class TestE2EHappyPath:
    @pytest.mark.anyio
    async def test_all_correct_and_persisted_artifacts(self, tmp_path):
        """Happy-path run should produce expected report and core artifacts."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_test")
        config = make_config(tmp_path)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        assert report["total"] == 3

        report_path = runner.root_dir / "report.json"
        assert report_path.exists()
        saved = orjson.loads(report_path.read_bytes())
        assert saved["accuracy"] == 1.0

        assert not (runner.root_dir / "manifest.json").exists()
        stages = await _stages_on_disk(task, runner.root_dir)
        assert stages == dict.fromkeys(range(3), TaskStage.FINAL)

        root = runner.root_dir
        jsonl_files = list(root.rglob("*.jsonl"))
        idx_files = list(root.rglob("*.idx"))
        assert len(jsonl_files) > 0
        assert len(idx_files) > 0


class TestE2ERunMetaTaskIdentity:
    """`meta.json` records which registered task produced the run (#49)."""

    @pytest.mark.anyio
    async def test_decorated_task_persists_its_registry_identity(
        self, tmp_path, decorated_mock_task_cls
    ):
        task = decorated_mock_task_cls(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            # Deliberately unlike the registered name. `Task.name` is a
            # user-chosen YAML key — under MultiTaskRunner it names the
            # result directory, and it is exactly what the persisted
            # identity must not be recovered from.
            name="whatever_the_yaml_called_it",
        )
        runner = TaskRunner(task, make_config(tmp_path))
        await runner.arun()

        meta = orjson.loads((runner.root_dir / "meta.json").read_bytes())
        assert meta["task"] == {
            "name": "e2e_identity_task",
            "display_name": "E2E Identity",
            "dataset": "stub_identity_dataset",
            "eval_mode": "clp",
            "n_shot": 2,
            "tags": ["english", "multiple-choice"],
            "status": "experimental",
            "reference_kind": "value",
        }
        assert task.name != meta["task"]["name"]
        assert meta["version"] == __version__

    @pytest.mark.anyio
    async def test_task_identity_and_model_provenance_coexist(
        self, tmp_path, decorated_mock_task_cls
    ):
        """Run identity and call provenance persist in their separate schemas."""
        task = decorated_mock_task_cls(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="identity_with_provenance",
        )
        runner = TaskRunner(task, make_config(tmp_path, record_each_stage=True))
        await runner.arun()

        meta = orjson.loads((runner.root_dir / "meta.json").read_bytes())
        assert meta["task"]["name"] == "e2e_identity_task"

        loader = TaskLoader(task=task, root_dir=runner.root_dir)
        contexts = await loader.load_initial_state()
        await loader.hydrate(
            contexts,
            set(),
            include_stages={TaskStage.FINAL},
            record_each_stage=True,
        )

        for ctx in contexts.values():
            assert isinstance(ctx.infer_result, ModelOutput)
            assert isinstance(ctx.infer_result.model["provenance"], ModelProvenance)

    @pytest.mark.anyio
    async def test_persisted_n_shot_is_the_run_not_the_declaration(
        self, tmp_path, decorated_mock_task_cls
    ):
        """The class declares `n_shot=2`; this run renders 7. A result
        directory is read to find out what the run did, so 7 is what lands —
        otherwise a `k` override is invisible after the fact."""
        task = decorated_mock_task_cls(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="shot_override",
        )
        task.n_shot = 7  # a real task sets this in __init__ from its knob
        runner = TaskRunner(task, make_config(tmp_path))
        await runner.arun()

        meta = orjson.loads((runner.root_dir / "meta.json").read_bytes())
        assert meta["task"]["n_shot"] == 7
        # The declaration itself is untouched — only the run's view moved.
        assert TASK_REGISTRY["e2e_identity_task"].n_shot == 2

    @pytest.mark.anyio
    async def test_undecorated_task_omits_the_block(self, tmp_path):
        task = MockTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="e2e_no_identity",
        )
        runner = TaskRunner(task, make_config(tmp_path))
        await runner.arun()

        meta = orjson.loads((runner.root_dir / "meta.json").read_bytes())
        assert "task" not in meta


def _samples_flagged(anomalies: dict, rule: str) -> int:
    """How many samples ``anomalies.json`` flags under *rule*, any iteration."""
    return sum(
        any(rule in rules for rules in iterations.values())
        for iterations in anomalies["samples"].values()
    )


async def _stages_on_disk(task, root: Path) -> dict:
    """Each sample's stage as a fresh loader reads it from the shards."""
    contexts = await TaskLoader(task=task, root_dir=root).load_initial_state()
    return {sid: ctx.stage for sid, ctx in contexts.items()}


def _write_meta(root: Path, task_block: object) -> Path:
    """Persist a `meta.json` whose `task` block is *whatever was passed* —
    malformed shapes included, since the gate has to survive them."""
    root.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {
        "version": __version__,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "deterministic": False,
    }
    if task_block is not None:
        meta["task"] = task_block
    (root / "meta.json").write_bytes(orjson.dumps(meta))
    return root


class TestReadRunVersion:
    """The single reader of `meta.json`'s version contract — public because the
    CLI explains a cross-version resume before any runner exists, and two
    readers would let the explanation drift from the gate."""

    def test_returns_the_recorded_version(self, tmp_path):
        root = _write_meta(tmp_path / "d", None)
        assert read_run_version(root) == __version__

    @pytest.mark.parametrize(
        "payload",
        [
            b"{ truncated",
            b'["not", "a", "mapping"]',
            b"{}",
            b'{"version": 7}',
            b'{"version": null}',
        ],
        ids=["unparseable", "not-a-mapping", "no-version", "not-a-string", "null"],
    )
    def test_unusable_meta_is_none(self, tmp_path, payload):
        root = tmp_path / "d"
        root.mkdir()
        (root / "meta.json").write_bytes(payload)
        assert read_run_version(root) is None

    def test_absent_file_is_none(self, tmp_path):
        assert read_run_version(tmp_path / "never-started") is None

    def test_the_gate_fail_closes_on_what_this_returns_none_for(self, tmp_path):
        """The reader is neutral about a missing version; interpreting it is the
        gate's decision."""
        root = tmp_path / "d"
        root.mkdir()
        (root / "meta.json").write_bytes(b"{}")
        assert read_run_version(root) is None
        with pytest.raises(ResumeVersionError, match="missing, unreadable"):
            gate_resume_version(root, __version__)


class TestFinishedDirOfAnotherTask:
    """A result dir is matched by path alone. Per-stage resume replaces the
    old name gate: another task's finished directory differs in its grading
    identities (the task class is part of each), so it is regraded, never
    handed back as this task's report."""

    @pytest.mark.anyio
    async def test_finished_dir_is_not_handed_to_another_task(
        self, tmp_path, decorated_mock_task_cls
    ):
        first = decorated_mock_task_cls(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="shared",
        )
        runner = TaskRunner(first, make_config(tmp_path))
        assert await runner.arun() is not None

        class OtherTask(MockTask):
            async def report(self, finals, fails):
                return {"other": len(finals)}

        other = TaskRunner(
            OtherTask(
                dataset=MockDataset(),
                model=MockChatModel(answers=DEFAULT_ANSWERS),
                name="shared",
            ),
            make_config(tmp_path, result_dir=str(runner.root_dir), resume=True),
        )
        report = await other.arun()
        assert report["other"] == 3
        meta = orjson.loads((runner.root_dir / "meta.json").read_bytes())
        assert meta["runs"][-1]["reran"] == ["postprocess", "feedback", "report"]


class TestE2EFailureRecovery:
    @pytest.mark.anyio
    async def test_sample_failure_captured(self, tmp_path):
        """A model exception should mark the sample as FAILED."""
        dataset = MockDataset()
        model = MockAlwaysFailModel()
        task = MockTask(dataset=dataset, model=model, name="e2e_fail")
        config = make_config(tmp_path)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 0.0
        assert report["total"] == 3

        stages = await _stages_on_disk(task, runner.root_dir)
        assert set(stages.values()) == {TaskStage.FAILED}


class TestE2EIterations:
    @pytest.mark.anyio
    async def test_multi_iteration_finalize(self, tmp_path):
        """Task that needs 2 iterations should complete with iteration=1."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockIterativeTask(dataset=dataset, model=model, name="e2e_iter")
        config = make_config(tmp_path, max_iterations=5)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["completed"] == 3
        assert report["failed"] == 0
        assert all(it == 1 for it in report["iterations"])

    @pytest.mark.anyio
    async def test_iteration_limit_causes_failure(self, tmp_path):
        """max_iterations=1 should cause iteration_limit failures."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockIterativeTask(dataset=dataset, model=model, name="e2e_iter_limit")
        config = make_config(tmp_path, max_iterations=1)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["completed"] == 0
        assert report["failed"] == 3

        stages = await _stages_on_disk(task, runner.root_dir)
        assert set(stages.values()) == {TaskStage.FAILED}


class TestE2EConcurrency:
    @pytest.mark.anyio
    async def test_serial_execution_with_limit_one(self, tmp_path):
        """Pipeline should work correctly with concurrency_limit=1 (serial)."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_conc")
        config = make_config(tmp_path, concurrency_limit=1)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        assert report["total"] == 3

    @pytest.mark.anyio
    async def test_global_concurrency_limit_allows_actual_concurrency(self, tmp_path):
        """
        concurrency_limit=10 with 6 samples should allow actual concurrent execution.
        """
        dataset = MockDataset(CONC_SAMPLES)
        model = MockChatModel(answers=CONC_ANSWERS)
        task = StageConcurrencyTrackingTask(
            dataset=dataset, model=model, name="e2e_global_conc"
        )
        config = make_config(tmp_path, concurrency_limit=10)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        # With limit=10 and 6 samples, multiple infer calls should overlap
        assert task.max_concurrent_infer > 1, (
            "Expected concurrent infer calls with concurrency_limit=10, "
            f"but max_concurrent_infer={task.max_concurrent_infer}. "
            "Global concurrency limit may be incorrectly serializing execution."
        )


class TestE2ERecordModes:
    @pytest.mark.anyio
    async def test_record_each_stage_modes(self, tmp_path):
        """record_each_stage toggles whether intermediate stage shards are persisted."""
        # (record_each_stage, expected_stage_dirs, result_dir)
        cases = [
            # Persist all stage snapshots.
            (
                True,
                {"final", "preprocessed", "inferred", "postprocessed"},
                str(tmp_path / "stage_true"),
            ),
            # Persist final stage only.
            (
                False,
                {"final"},
                str(tmp_path / "stage_false"),
            ),
        ]
        for record_each_stage, expected_stage_dirs, result_dir in cases:
            dataset = MockDataset()
            model = MockChatModel(answers=DEFAULT_ANSWERS)
            task = MockTask(dataset=dataset, model=model, name="e2e_stage_mode")
            config = make_config(
                tmp_path,
                result_dir=result_dir,
                record_each_stage=record_each_stage,
            )

            runner = TaskRunner(task, config)
            report = await runner.arun()

            assert report["accuracy"] == 1.0
            stage_dirs = {p.parent.name for p in runner.root_dir.rglob("*.jsonl")}
            assert "final" in stage_dirs
            if record_each_stage:
                assert expected_stage_dirs.issubset(stage_dirs)
            else:
                assert stage_dirs == {"final"}


# ===================================================================
# P1: Stage-Level Concurrency Enforcement
# ===================================================================
class StageConcurrencyTrackingTask(Task):
    """Task that tracks max concurrent infer calls via a shared counter."""

    model_type = "chat"

    def __init__(self, dataset, model, name=None):
        super().__init__(dataset=dataset, model=model, name=name)
        self.max_concurrent_infer = 0
        self._current_concurrent_infer = 0

    async def preprocess(self, raw, ctx):
        return raw["question"]

    async def infer(self, pre, ctx):
        self._current_concurrent_infer += 1
        if self._current_concurrent_infer > self.max_concurrent_infer:
            self.max_concurrent_infer = self._current_concurrent_infer
        try:
            # Small sleep to create overlap window for concurrency measurement
            await anyio.sleep(0.01)
            return await self.model.agenerate(pre)
        finally:
            self._current_concurrent_infer -= 1

    async def postprocess(self, inf, ctx):
        return inf.texts[0].strip()

    async def feedback(self, post, ctx):
        correct = post == ctx.raw_sample["answer"]
        return True, {"correct": correct}

    async def report(self, finals, fails):
        total = len(finals) + len(fails)
        correct = sum(
            1 for f in finals if f.feedback_result and f.feedback_result["correct"]
        )
        return {"accuracy": correct / total if total else 0.0, "total": total}


CONC_SAMPLES = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(6)]
CONC_ANSWERS = {f"Q{i}": f"A{i}" for i in range(6)}


class TestE2EStageConcurrency:
    @pytest.mark.anyio
    async def test_stage_concurrency_limit_enforced(self, tmp_path):
        """concurrency_limits={'infer': 1} should limit infer to 1 concurrent sample."""
        dataset = MockDataset(CONC_SAMPLES)
        model = MockChatModel(answers=CONC_ANSWERS)
        task = StageConcurrencyTrackingTask(
            dataset=dataset, model=model, name="e2e_stage_conc"
        )
        config = make_config(
            tmp_path,
            concurrency_limits={"infer": 1},
        )

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        # Must be exactly 1: proves the limiter is working AND that
        # the tracking logic itself is functional (not stuck at 0)
        assert task.max_concurrent_infer == 1

    @pytest.mark.anyio
    async def test_stage_concurrency_limit_allows_higher(self, tmp_path):
        """
        concurrency_limits={'infer': 4} should allow up to 4 concurrent infer calls.
        """
        dataset = MockDataset(CONC_SAMPLES)
        model = MockChatModel(answers=CONC_ANSWERS)
        task = StageConcurrencyTrackingTask(
            dataset=dataset, model=model, name="e2e_stage_conc_high"
        )
        config = make_config(
            tmp_path,
            concurrency_limits={"infer": 4},
        )

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        # Must be > 1 (proves concurrency actually happens) and <= 4 (limit respected)
        assert task.max_concurrent_infer > 1
        assert task.max_concurrent_infer <= 4


# ===================================================================
# P2: Edge Cases
# ===================================================================
class TestE2EEdgeCases:
    @pytest.mark.anyio
    async def test_empty_dataset(self, tmp_path):
        """Empty dataset should produce a report without crashing."""
        dataset = MockDataset([])
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_empty")
        config = make_config(tmp_path)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["total"] == 0
        saved_report = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert saved_report["total"] == 0

    @pytest.mark.anyio
    async def test_max_retries_exhausted(self, tmp_path):
        """Samples exceeding max_retries should be marked FAILED and not retried."""
        dataset = MockDataset()
        result_dir = str(tmp_path / "max_retry_results")

        # First run: all samples fail
        model_fail = MockAlwaysFailModel()
        task1 = MockTask(dataset=dataset, model=model_fail, name="e2e_max_retry")
        config1 = make_config(tmp_path, result_dir=result_dir, max_retries=0)
        runner1 = TaskRunner(task1, config1)
        report1 = await runner1.arun()
        assert report1["total"] == 3
        assert report1["accuracy"] == 0.0

        # Resume: max_retries=0 means no retries allowed
        model_ok = MockChatModel(answers=DEFAULT_ANSWERS)
        task2 = MockTask(dataset=dataset, model=model_ok, name="e2e_max_retry")
        config2 = make_config(
            tmp_path, result_dir=result_dir, resume=True, max_retries=0
        )
        runner2 = TaskRunner(task2, config2)
        report2 = await runner2.arun()

        # All samples should still be failed (no retries allowed)
        assert report2["accuracy"] == 0.0
        assert report2["total"] == 3

        # The shards confirm all samples are still FAILED
        stages = await _stages_on_disk(task2, runner2.root_dir)
        assert stages == dict.fromkeys(range(3), TaskStage.FAILED)

    @pytest.mark.anyio
    async def test_retry_succeeds_on_resume(self, tmp_path):
        """Failed samples should succeed on resume when max_retries > 0."""
        dataset = MockDataset()
        result_dir = str(tmp_path / "retry_results")

        # First run: all samples fail
        model_fail = MockAlwaysFailModel()
        task1 = MockTask(dataset=dataset, model=model_fail, name="e2e_retry")
        config1 = make_config(tmp_path, result_dir=result_dir, max_retries=1)
        runner1 = TaskRunner(task1, config1)
        report1 = await runner1.arun()
        assert report1["accuracy"] == 0.0

        # Resume with max_retries=1 and a working model — should succeed
        model_ok = MockChatModel(answers=DEFAULT_ANSWERS)
        task2 = MockTask(dataset=dataset, model=model_ok, name="e2e_retry")
        config2 = make_config(
            tmp_path, result_dir=result_dir, resume=True, max_retries=1
        )
        runner2 = TaskRunner(task2, config2)
        report2 = await runner2.arun()

        assert report2["accuracy"] == 1.0
        assert report2["total"] == 3

        stages = await _stages_on_disk(task2, runner2.root_dir)
        assert stages == dict.fromkeys(range(3), TaskStage.FINAL)

    @pytest.mark.anyio
    async def test_all_samples_fail_report(self, tmp_path):
        """
        When all samples fail, report() receives finals=[] and fails=[...] correctly.
        """
        dataset = MockDataset()
        model = MockAlwaysFailModel(error=RuntimeError)
        task = MockTask(dataset=dataset, model=model, name="e2e_all_fail")
        config = make_config(tmp_path)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 0.0
        assert report["total"] == 3

    @pytest.mark.anyio
    async def test_concurrent_shard_writes(self, tmp_path):
        """High concurrency with small shard_samples should not corrupt data."""
        many_samples = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(20)]
        many_answers = {f"Q{i}": f"A{i}" for i in range(20)}

        dataset = MockDataset(many_samples)
        model = MockChatModel(answers=many_answers)
        task = MockTask(dataset=dataset, model=model, name="e2e_shard_conc")
        # Small shard_samples forces multiple shards
        config = make_config(tmp_path, shard_samples=4, concurrency_limit=10)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        assert report["total"] == 20

        # Every sample is final on disk
        stages = await _stages_on_disk(task, runner.root_dir)
        assert stages == dict.fromkeys(range(20), TaskStage.FINAL)


# ===================================================================
# P3: Edge Cases – init-time guard rails
# ===================================================================
class TestE2ERunnerGuardRails:
    def test_init_guard_rails_raise(self, tmp_path):
        """Invalid result_dir setups should fail at TaskRunner initialization."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)

        file_path = tmp_path / "not_a_dir.json"
        file_path.write_text("{}")
        task_file = MockTask(dataset=dataset, model=model, name="e2e_file_dir_init")
        file_cfg = make_config(tmp_path, result_dir=str(file_path))
        with pytest.raises(ValueError):
            TaskRunner(task_file, file_cfg)

        result_dir = tmp_path / "existing_run"
        result_dir.mkdir()
        (result_dir / "meta.json").write_bytes(
            orjson.dumps(
                {
                    "version": __version__,
                    "result_schema_version": RESULT_SCHEMA_VERSION,
                    "runs": [{"start": "fresh"}],
                }
            )
        )
        task_existing = MockTask(dataset=dataset, model=model, name="e2e_existing")
        existing_cfg = make_config(tmp_path, result_dir=str(result_dir), resume=False)
        # Back-compat: keep both the subclass and FileExistsError assertions.
        with pytest.raises(ResultDirExistsError) as exc_info:
            TaskRunner(task_existing, existing_cfg)
        assert isinstance(exc_info.value, FileExistsError)
        assert exc_info.value.path == result_dir
        msg = str(exc_info.value)
        assert "resume=True" in msg
        assert "--resume" not in msg

    def test_sync_run_wrapper(self, tmp_path):
        """runner.run() (sync) should block and return the same report as arun()."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_sync_run")
        config = make_config(tmp_path)

        runner = TaskRunner(task, config)
        report = runner.run()

        assert report["accuracy"] == 1.0
        assert report["total"] == 3


# ===================================================================
# P4: TaskStageOutput and list[ModelOutput] meta paths
# ===================================================================
class ListModelOutputTask(Task):
    """Task whose infer() returns a list[ModelOutput] to test auto-meta aggregation."""

    model_type = "chat"

    async def preprocess(self, raw, ctx):
        return raw["question"]

    async def infer(self, pre, ctx):
        # Return a list of ModelOutputs — exercises _build_auto_meta list branch
        out1 = await self.model.agenerate(pre)
        out2 = await self.model.agenerate(pre)
        return [out1, out2]

    async def postprocess(self, inf, ctx):
        # inf is a list of ModelOutputs
        return inf[0].texts[0].strip() if inf else ""

    async def feedback(self, post, ctx):
        correct = post == ctx.raw_sample["answer"]
        return True, {"correct": correct}

    async def report(self, finals, fails):
        total = len(finals) + len(fails)
        correct = sum(
            1 for f in finals if f.feedback_result and f.feedback_result["correct"]
        )
        return {"accuracy": correct / total if total else 0.0, "total": total}


class TestE2EListModelOutput:
    @pytest.mark.anyio
    async def test_list_model_output_runs_successfully(self, tmp_path):
        """infer() returning list[ModelOutput] should complete without errors."""
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = ListModelOutputTask(dataset=dataset, model=model, name="e2e_list_mo")
        config = make_config(tmp_path, record_meta=True)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["total"] == 3
        assert report["accuracy"] == 1.0


# ===================================================================
# P5: stage_meta_hooks config path
# ===================================================================
class TestE2EStagMetaHooks:
    @pytest.mark.anyio
    async def test_stage_meta_hook_called(self, tmp_path):
        """stage_meta_hook should be called and its return value merged into meta."""
        hook_calls: list[str] = []

        def my_hook(_val, stage, _ctx):
            hook_calls.append(stage.value)
            return {"custom_tag": "test_hook"}

        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_hook")
        config = make_config(tmp_path, stage_meta_hook=my_hook, record_meta=True)

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        # Hook should have been called for each stage of each sample
        assert len(hook_calls) > 0

    @pytest.mark.anyio
    async def test_stage_meta_hooks_dict_called_per_stage(self, tmp_path):
        """stage_meta_hooks dict should only call the hook for the matching stage."""
        from sieval.core.tasks.context import TaskStage

        infer_calls: list = []
        feedback_calls: list = []

        def infer_hook(_val, _stage, ctx):
            infer_calls.append(ctx.sample_id)
            return {"hook": "infer_hook"}

        def feedback_hook(_val, _stage, ctx):
            feedback_calls.append(ctx.sample_id)
            return {"hook": "feedback_hook"}

        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="e2e_hooks_dict")
        config = make_config(
            tmp_path,
            stage_meta_hooks={
                TaskStage.INFERRED: infer_hook,
                TaskStage.FEEDBACK: feedback_hook,
            },
            record_meta=True,
        )

        runner = TaskRunner(task, config)
        report = await runner.arun()

        assert report["accuracy"] == 1.0
        # infer hook called once per sample
        assert len(infer_calls) == 3
        # feedback hook called once per sample
        assert len(feedback_calls) == 3


# ===================================================================
# _resolve_result_dir: auto timestamp path and auto-resume path
# ===================================================================
class TestResolveResultDir:
    def test_no_result_dir_creates_timestamped_path(self, tmp_path, monkeypatch):
        """Without result_dir, a timestamped subdir under outputs/<task> is created."""
        # Run inside tmp_path to avoid creating real outputs/
        monkeypatch.chdir(tmp_path)

        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="ts_task")
        config = make_config(tmp_path, result_dir=None)

        runner = TaskRunner(task, config)
        # root_dir is set on init; should be outputs/ts_task/<14-digit timestamp>
        import re

        assert re.fullmatch(r"\d{14}", runner.root_dir.name)
        assert runner.root_dir.parent.name == "ts_task"
        assert runner.root_dir.parent.parent.name == "outputs"

    @pytest.mark.anyio
    async def test_auto_resume_picks_latest_timestamped_dir(
        self, tmp_path, monkeypatch
    ):
        """
        With auto_resume and no explicit result_dir, the latest timestamp dir is used.
        """
        monkeypatch.chdir(tmp_path)

        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task_name = "auto_resume_ts"

        # First run: creates a timestamped dir
        task1 = MockTask(dataset=dataset, model=model, name=task_name)
        config1 = make_config(tmp_path, result_dir=None)
        runner1 = TaskRunner(task1, config1)
        report1 = await runner1.arun()
        assert report1 is not None
        first_dir = runner1.root_dir

        # Sanity: a run started there
        assert run_started(first_dir)

        # Second run with auto_resume: should pick up the same directory
        task2 = MockTask(dataset=dataset, model=model, name=task_name)
        config2 = make_config(tmp_path, result_dir=None, resume=True)
        runner2 = TaskRunner(task2, config2)
        report2 = await runner2.arun()

        assert report2 == report1
        assert runner2.root_dir == first_dir

    def test_resume_dir_selection_respects_auto_resume_flag(
        self, tmp_path, monkeypatch
    ):
        """resume=True should reuse latest dir; resume=False should not."""
        monkeypatch.chdir(tmp_path)

        task_name = "resume_flag_semantics"
        root_abs = tmp_path / "outputs" / task_name
        root_rel = Path("outputs") / task_name
        older = root_abs / "20240101010101"
        latest = root_abs / "20240102020202"
        older.mkdir(parents=True, exist_ok=True)
        latest.mkdir(parents=True, exist_ok=True)
        # Real resumable dirs always carry a meta.json handshake (Task 4);
        # give the fabricated fixture one so the version gate (Task 5) sees
        # an EXACT match and this test stays focused on dir-selection logic.
        for d in (older, latest):
            (d / "meta.json").write_bytes(
                orjson.dumps(
                    {
                        "version": __version__,
                        "result_schema_version": RESULT_SCHEMA_VERSION,
                        "deterministic": False,
                    }
                )
            )

        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)

        resumed_runner = TaskRunner(
            MockTask(dataset=dataset, model=model, name=task_name),
            make_config(tmp_path, result_dir=None, resume=True),
        )
        assert resumed_runner.root_dir == root_rel / latest.name

        fresh_runner = TaskRunner(
            MockTask(dataset=dataset, model=model, name=task_name),
            make_config(tmp_path, result_dir=None, resume=False),
        )
        assert fresh_runner.root_dir.parent == root_rel
        assert fresh_runner.root_dir not in {
            root_rel / older.name,
            root_rel / latest.name,
        }


class TestNormalizeLimits:
    def _make_runner(self, tmp_path):
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="norm_limits")
        config = make_config(tmp_path)
        return TaskRunner(task, config)

    def test_taskaction_key_is_normalized(self, tmp_path):
        from sieval.core.tasks.consts import TaskAction

        runner = self._make_runner(tmp_path)
        result = runner._normalize_limits({TaskAction.INFER: 3})
        assert result == {"infer": 3}

    def test_string_key_is_preserved(self, tmp_path):
        runner = self._make_runner(tmp_path)
        result = runner._normalize_limits({"infer": 2, "feedback": 4})
        assert result == {"infer": 2, "feedback": 4}

    def test_unknown_key_is_ignored(self, tmp_path):
        runner = self._make_runner(tmp_path)
        result = runner._normalize_limits({"unknown_stage": 5, "infer": 1})
        assert "unknown_stage" not in result
        assert result["infer"] == 1

    def test_none_returns_empty(self, tmp_path):
        runner = self._make_runner(tmp_path)
        assert runner._normalize_limits(None) == {}


class TestRunnerFastResumeAnomaly:
    @staticmethod
    async def _finished(tmp_path, name, **cfg):
        task = MockTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name=name,
        )
        result_dir = str(tmp_path / name)
        await TaskRunner(task, make_config(tmp_path, result_dir=result_dir)).arun()
        model = MockCountingChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name=name)
        runner = TaskRunner(
            task,
            make_config(tmp_path, result_dir=result_dir, resume=True, **cfg),
        )
        return runner, model

    @pytest.mark.anyio
    async def test_fast_resume_rewrites_anomalies_from_the_shards(self, tmp_path):
        """A fast resume finalizes like any exit: `anomalies.json` is rebuilt
        from every recorded sample, with this run's rules."""
        runner, model = await self._finished(
            tmp_path, "regen", detect_anomalies=True, detect_anomalies_on_resume=True
        )
        cached = orjson.loads((runner.root_dir / "report.json").read_bytes())
        report = await runner.arun()
        assert report == cached
        assert model.call_count == 0
        anomalies = orjson.loads((runner.root_dir / "anomalies.json").read_bytes())
        assert anomalies["meta"]["rules_hash"] == get_rules_hash()

    @pytest.mark.anyio
    async def test_fast_resume_anomalies_need_both_flags(self, tmp_path):
        runner, _ = await self._finished(
            tmp_path, "gate", detect_anomalies=False, detect_anomalies_on_resume=True
        )
        await runner.arun()
        assert not (runner.root_dir / "anomalies.json").exists()
        runner, _ = await self._finished(
            tmp_path, "gate2", detect_anomalies=True, detect_anomalies_on_resume=False
        )
        await runner.arun()
        assert not (runner.root_dir / "anomalies.json").exists()

    @pytest.mark.anyio
    async def test_cached_report_not_used_when_its_counts_are_not_all_final(
        self, tmp_path
    ):
        """A cached report is reused only when its `sieval` counts say every
        sample ended final; otherwise the full path runs."""
        runner, _ = await self._finished(tmp_path, "incomplete")
        path = runner.root_dir / "report.json"
        cached = orjson.loads(path.read_bytes())
        cached["sieval"]["final"] = 2
        cached["accuracy"] = -1.0
        path.write_bytes(orjson.dumps(cached))
        report = await runner.arun()
        assert report["accuracy"] == 1.0
        assert report["sieval"]["final"] == 3

    @pytest.mark.anyio
    async def test_resume_seeds_progress_from_terminal_contexts_and_anomalies(
        self, tmp_path, monkeypatch
    ):
        samples = [
            {"question": "q0", "answer": "a0"},
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
            {"question": "q3", "answer": "a3"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(answers={"q2": "a2"})
        task = MockTask(dataset=dataset, model=model, name="resume_progress_seed")
        runner = TaskRunner(
            task,
            make_config(tmp_path, resume=True, detect_anomalies=True),
        )

        final_ctx = task.make_context(0, samples[0]).to_final()
        failed_ctx = task.make_context(1, samples[1]).to_failed(
            TaskAction.INFER, "exception::RuntimeError", "boom"
        )
        active_ctx = task.make_context(2, samples[2])
        final_ctx_2 = task.make_context(3, samples[3]).to_final()

        completed_ids_seen: list[str | int] = []
        failed_ids_seen: list[str | int] = []
        anomaly_ids_seen: list[str | int] = []
        anomaly_details_seen: dict[str, int] = {}
        update_calls: list[ProgressUpdateCall] = []

        class _FakeProgress:
            def __init__(self, **_kwargs):
                return

            def init_state(
                self,
                done_ids: list[str | int],
                failed_ids: list[str | int] | None = None,
                anomaly_ids: list[str | int] | None = None,
                anomaly_details: dict[str, int] | None = None,
            ) -> None:
                completed_ids_seen.extend(done_ids)
                if failed_ids:
                    failed_ids_seen.extend(failed_ids)
                if anomaly_ids:
                    anomaly_ids_seen.extend(anomaly_ids)
                if anomaly_details:
                    anomaly_details_seen.update(anomaly_details)

            def tick(self, *_args, **_kwargs):
                return

            def update(
                self,
                sample_id: str | int,
                current_hydrated_count: int,
                failed: bool = False,
                anomalies: set[str] | None = None,
            ) -> None:
                update_calls.append(
                    {
                        "sample_id": sample_id,
                        "current_hydrated_count": current_hydrated_count,
                        "failed": failed,
                        "anomalies": anomalies,
                    }
                )

            def set_status(self, *_args, **_kwargs):
                return

            def write_in(self, _group):
                return

            async def aclose(self):
                return

            def finish(self):
                return

        def _detect(ctx: TaskContext, *, task_tags: set[str]) -> dict[str, list[int]]:  # noqa: ARG001
            assert ctx.stage == TaskStage.FINAL
            if ctx.sample_id in {0, 2, 3}:
                return {"rule_a": [3, 1]}
            return {}

        anomaly_save = AsyncMock(return_value=None)
        monkeypatch.setattr(
            "sieval.core.runners.runner.TaskProgress",
            _FakeProgress,
        )
        monkeypatch.setattr(
            runner._loader,
            "load_cached_report",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(
                return_value={
                    0: final_ctx,
                    1: failed_ctx,
                    2: active_ctx,
                    3: final_ctx_2,
                }
            ),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))
        monkeypatch.setattr(runner._anomaly_detector, "detect", _detect)
        monkeypatch.setattr(
            runner._anomaly_detector,
            "write",
            anomaly_save,
        )

        report = await runner.arun()

        assert report["total"] == 4
        assert set(completed_ids_seen) == {0, 1, 3}
        assert failed_ids_seen == [1]
        assert anomaly_ids_seen == [0, 3]
        assert anomaly_details_seen == {"rule_a": 2}
        assert any(
            call["sample_id"] == 2 and call["anomalies"] == {"rule_a"}
            for call in update_calls
        )

        anomaly_call = anomaly_save.await_args
        assert anomaly_call is not None
        saved_results = anomaly_call.args[0]
        assert saved_results[0][0]["rule_a"] == [1, 3]
        assert saved_results[2][0]["rule_a"] == [1, 3]
        assert saved_results[3][0]["rule_a"] == [1, 3]

    @pytest.mark.anyio
    async def test_early_exit_hydrate_flags_and_report_save_contract(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([])
        model = MockChatModel()
        task = MockTask(dataset=dataset, model=model, name="early_exit_contract")
        runner = TaskRunner(task, make_config(tmp_path))

        load_initial_state = AsyncMock(return_value={})
        hydrate = AsyncMock(return_value=None)
        report_payload = {"total": 0}
        task_report = AsyncMock(return_value=report_payload)
        save_report = AsyncMock(return_value=None)

        monkeypatch.setattr(runner._loader, "load_initial_state", load_initial_state)
        monkeypatch.setattr(runner._loader, "hydrate", hydrate)
        monkeypatch.setattr(task, "report", task_report)
        monkeypatch.setattr(runner._saver, "save_report", save_report)

        report = await runner.arun()

        assert report == report_payload
        assert hydrate.await_count == 2
        hydrate_call = hydrate.await_args_list[-1]
        assert hydrate_call is not None
        assert hydrate_call.kwargs["include_stages"] == {
            TaskStage.FINAL,
            TaskStage.FAILED,
        }
        assert hydrate_call.kwargs["prepare_retries"] is False
        assert hydrate_call.kwargs["record_each_stage"] == runner._record_each_stage
        save_report.assert_awaited_once_with(report_payload)

    @pytest.mark.anyio
    async def test_all_terminal_resume_short_circuits_without_progress_loop(
        self, tmp_path, monkeypatch
    ):
        samples = [
            {"question": "q0", "answer": "a0"},
            {"question": "q1", "answer": "a1"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(answers={"q0": "a0", "q1": "a1"})
        task = MockTask(dataset=dataset, model=model, name="all_terminal_resume")
        runner = TaskRunner(task, make_config(tmp_path, resume=True))

        terminal_ctx = {
            0: task.make_context(0, samples[0]).to_final(),
            1: task.make_context(1, samples[1]).to_final(),
        }

        monkeypatch.setattr(
            runner._loader,
            "load_cached_report",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value=terminal_ctx),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        run_streams = AsyncMock()
        monkeypatch.setattr(runner, "_run_streams", run_streams)

        with anyio.fail_after(1):
            report = await runner.arun()

        assert report["total"] == 2
        # The progress loop never ran; the view is still refreshed to finished.
        run_streams.assert_not_awaited()


class TestRunnerResumeState:
    @pytest.mark.anyio
    async def test_resume_backfills_missing_raw_sample_from_dataset(
        self, tmp_path, monkeypatch
    ):
        sample = {"question": "What is 1+1?", "answer": "2"}
        dataset = MockDataset([sample])
        model = MockChatModel(answers={"What is 1+1?": "2"})
        task = MockTask(dataset=dataset, model=model, name="resume_raw_backfill")
        runner = TaskRunner(task, make_config(tmp_path))

        # Use TaskContext directly to ensure raw_sample is truly missing.
        ctx_missing_raw = TaskContext(sample_id=0, raw_sample=None)
        observed_feedback_ctx: dict[str, object] = {}

        async def _feedback(post, ctx):
            observed_feedback_ctx["raw_sample"] = ctx.raw_sample
            return True, {
                "correct": post == ctx.raw_sample["answer"],
                "predicted": post,
            }

        monkeypatch.setattr(task, "feedback", _feedback)
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={0: ctx_missing_raw}),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        report = await runner.arun()
        assert report["accuracy"] == 1.0
        assert report["total"] == 1
        assert observed_feedback_ctx["raw_sample"] == sample

    @pytest.mark.anyio
    async def test_resume_backfill_stamps_the_rows_copy_number(
        self, tmp_path, monkeypatch
    ):
        """Both seams that attach a row to a context stamp it the same way.

        Sample 1 arrives as a resumed skeleton and gets its row backfilled; sample 0
        is fresh and gets it from ``make_context``.
        """
        sample = {"question": "What is 1+1?", "answer": "2"}
        dataset = MockDataset([sample]).repeat(2)
        model = MockChatModel(answers={"What is 1+1?": "2"})
        task = MockTask(dataset=dataset, model=model, name="resume_repeat_index")
        runner = TaskRunner(task, make_config(tmp_path))

        # Bare, the way the loader hands back a skeleton whose row is unfetched.
        bare = TaskContext(sample_id=1, raw_sample=None)
        observed: dict[str | int, int | None] = {}

        async def _feedback(post, ctx):
            observed[ctx.sample_id] = ctx.repeat_index
            return True, {"correct": True, "predicted": post}

        monkeypatch.setattr(task, "feedback", _feedback)
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={1: bare}),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        await runner.arun()
        assert observed == {0: 0, 1: 1}

    @pytest.mark.anyio
    async def test_a_failed_samples_state_round_trips_through_its_idx(self, tmp_path):
        """The `.idx` line carries what the manifest used to: stage, iteration,
        error action and reason, retry count."""
        from sieval.core.tasks.saver import TaskSaver

        dataset = MockDataset([{"question": "What is 1+1?", "answer": "2"}])
        task = MockTask(dataset=dataset, model=MockChatModel(), name="idx_state")
        failed_ctx = replace(
            task.make_context(0, {"question": "What is 1+1?", "answer": "2"}).to_failed(
                TaskAction.INFER, "exception::RuntimeError", "boom"
            ),
            retry_count=2,
        )
        saver = TaskSaver(root_dir=tmp_path)
        await saver.write_records([failed_ctx])

        [loaded] = (
            await TaskLoader(task=task, root_dir=tmp_path).load_initial_state()
        ).values()
        assert loaded.stage is TaskStage.FAILED
        assert loaded.iteration == 0
        assert loaded.error_action is TaskAction.INFER
        assert loaded.error_reason == "exception::RuntimeError"
        assert loaded.retry_count == 2

    @pytest.mark.anyio
    async def test_retry_limit_failure_reason_and_message_are_user_visible(
        self, tmp_path, monkeypatch
    ):
        sample = {"question": "q", "answer": "a"}
        dataset = MockDataset([sample])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="resume_retry_limit")
        runner = TaskRunner(
            task,
            make_config(tmp_path, resume=True, max_retries=1),
        )

        in_retry = replace(task.make_context(0, sample), retry_count=2)
        observed_failure: dict[str, str | None] = {}

        async def _report(_finals, fails):
            assert len(fails) == 1
            observed_failure["reason"] = fails[0].error_reason
            observed_failure["msg"] = fails[0].error_msg
            return {"total": 1}

        monkeypatch.setattr(task, "report", _report)
        monkeypatch.setattr(
            runner._loader, "load_cached_report", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={0: in_retry}),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        report = await runner.arun()
        assert report["total"] == 1
        assert observed_failure["reason"] == "retry_limit"
        assert observed_failure["msg"] == "Max retries 1 reached"


class TestRunnerInternalBranches:
    @pytest.mark.anyio
    async def test_set_runtime_context_recomputes_buffer_capacity_from_effective_limits(
        self, tmp_path, monkeypatch
    ):
        """Runtime context should affect the stream capacities used during execution."""
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        runner = TaskRunner(
            MockTask(dataset=dataset, model=model, name="runtime_ctx_capacity"),
            make_config(
                tmp_path,
                record_each_stage=True,
                concurrency_limit=10,
                concurrency_limits={"infer": 8, "feedback": 5},
            ),
        )

        runner.set_runtime_context(
            shared_global_limiter=anyio.CapacityLimiter(4),
            shared_stage_limiters={},
            progress_position=2,
            shared_global_limit=4,
            shared_stage_limits={"infer": 6, "feedback": 2},
        )

        expected = compute_stream_buffer_capacity(
            True,
            4,
            {"infer": 6, "feedback": 2},
        )
        baseline_without_record_each_stage = compute_stream_buffer_capacity(
            False,
            4,
            {"infer": 6, "feedback": 2},
        )

        observed_buffer_sizes: list[int | None] = []
        original_create_stream = anyio.create_memory_object_stream

        def _capture_stream_buffer_size(*args, **kwargs):
            if args:
                observed_buffer_sizes.append(args[0])
            else:
                observed_buffer_sizes.append(kwargs.get("max_buffer_size"))
            return original_create_stream(*args, **kwargs)

        monkeypatch.setattr(
            anyio,
            "create_memory_object_stream",
            _capture_stream_buffer_size,
        )

        report = await runner.arun()

        assert report["total"] == 1
        assert observed_buffer_sizes[:2] == [expected, expected]
        assert expected > baseline_without_record_each_stage

    @pytest.mark.anyio
    async def test_progress_init_receives_log_pct_interval_and_dict_details(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="progress_init_args")
        config = make_config(
            tmp_path,
            progress_log_pct_interval=3.5,
            detect_anomalies=False,
        )
        runner = TaskRunner(task, config)

        init_kwargs_seen: dict[str, object] | None = None
        init_state_kwargs_seen: dict[str, object] | None = None

        class _FakeProgress:
            def __init__(self, **kwargs: object) -> None:
                nonlocal init_kwargs_seen
                init_kwargs_seen = kwargs

            def init_state(self, *_args: object, **kwargs: object) -> None:
                nonlocal init_state_kwargs_seen
                init_state_kwargs_seen = kwargs

            def tick(self, *_args: object, **_kwargs: object) -> None:
                return

            def update(self, *_args: object, **_kwargs: object) -> None:
                return

            def set_status(self, *_args: object, **_kwargs: object) -> None:
                return

            def write_in(self, _group: object) -> None:
                return

            async def aclose(self) -> None:
                return

            def finish(self) -> None:
                return

        monkeypatch.setattr(
            "sieval.core.runners.runner.TaskProgress",
            _FakeProgress,
        )

        report = await runner.arun()
        assert report["accuracy"] == 1.0
        assert report["total"] == 1

        assert init_kwargs_seen is not None
        init_kwargs = init_kwargs_seen
        assert init_kwargs["total"] == 1
        assert init_kwargs["desc"] == f"Running {task.name}"
        assert init_kwargs["position"] == 0
        assert init_kwargs["show_progress"] is False
        assert init_kwargs["root_dir"] == runner.root_dir
        assert init_kwargs["log_interval"] == config.progress_log_interval
        assert init_kwargs["log_pct_interval"] == 3.5
        assert init_kwargs["dump_progress"] is False
        assert init_kwargs["dump_interval"] == config.progress_dump_interval

        assert init_state_kwargs_seen is not None
        init_state_kwargs = init_state_kwargs_seen
        anomaly_details = init_state_kwargs["anomaly_details"]
        assert isinstance(anomaly_details, dict)
        assert getattr(anomaly_details, "default_factory", None) is int

    @pytest.mark.anyio
    async def test_progress_update_contract_for_mixed_outcomes(
        self, tmp_path, monkeypatch
    ):
        samples = [
            {"question": "q_ok", "answer": "a_ok", "raise_preprocess": False},
            {"question": "q_fail", "answer": "a_fail", "raise_preprocess": True},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(answers={"q_ok": "a_ok"})
        task = MixedOutcomeTask(dataset=dataset, model=model, name="progress_contract")
        runner = TaskRunner(task, make_config(tmp_path, detect_anomalies=True))

        updates: list[ProgressUpdateCall] = []
        ticks: list[int] = []

        class _FakeProgress:
            def __init__(self, **_kwargs: object) -> None:
                return

            def init_state(self, *_args: object, **_kwargs: object) -> None:
                return

            def tick(self, current_hydrated_count: int) -> None:
                ticks.append(current_hydrated_count)

            def update(
                self,
                sample_id: str | int,
                current_hydrated_count: int,
                failed: bool = False,
                anomalies: set[str] | None = None,
            ) -> None:
                updates.append(
                    {
                        "sample_id": sample_id,
                        "current_hydrated_count": current_hydrated_count,
                        "failed": failed,
                        "anomalies": anomalies,
                    }
                )

            def set_status(self, *_args: object, **_kwargs: object) -> None:
                return

            def write_in(self, _group: object) -> None:
                return

            async def aclose(self) -> None:
                return

            def finish(self) -> None:
                return

        def _detect(ctx: TaskContext, *, task_tags: set[str]) -> dict[str, list[int]]:  # noqa: ARG001
            assert ctx.stage == TaskStage.FINAL
            if ctx.sample_id == 0:
                return {"quality_rule": [2, 1]}
            return {}

        monkeypatch.setattr(
            "sieval.core.runners.runner.TaskProgress",
            _FakeProgress,
        )
        monkeypatch.setattr(runner._anomaly_detector, "detect", _detect)

        report = await runner.arun()
        assert report["total"] == 2
        assert len(updates) == 2

        by_id = {call["sample_id"]: call for call in updates}
        assert by_id[0]["failed"] is False
        assert by_id[0]["anomalies"] == {"quality_rule"}
        assert by_id[1]["failed"] is True
        assert by_id[1]["anomalies"] is None
        assert max(call["current_hydrated_count"] for call in updates) == 2
        assert ticks
        assert all(isinstance(v, int) for v in ticks)

    @pytest.mark.anyio
    async def test_prepare_limiters_receives_runner_local_limit(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="prepare_limiters_args")
        runner = TaskRunner(
            task,
            make_config(
                tmp_path,
                concurrency_limit=3,
                concurrency_limits={"infer": 2},
            ),
        )
        captured: dict[str, object] = {}

        def _fake_prepare(local_limit, stage_limits):
            captured["local_limit"] = local_limit
            captured["stage_limits"] = stage_limits
            return None, {}

        monkeypatch.setattr(
            "sieval.core.runners.runner.prepare_limiters",
            _fake_prepare,
        )

        report = await runner.arun()

        assert report["total"] == 1
        assert captured["local_limit"] == 3
        assert captured["stage_limits"] == {"infer": 2}

    @pytest.mark.anyio
    async def test_run_one_stage_returns_when_no_next_action(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([])
        model = MockChatModel()
        task = MockTask(dataset=dataset, model=model, name="internal_no_action")
        runner = TaskRunner(task, make_config(tmp_path))

        execute_stage_logic = AsyncMock()
        monkeypatch.setattr(runner, "_execute_stage_logic", execute_stage_logic)
        final_ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_final()

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._run_one_stage(final_ctx, send)

        execute_stage_logic.assert_not_awaited()

    @pytest.mark.anyio
    async def test_execute_stage_logic_records_non_null_timing_meta(self, tmp_path):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_timing_meta")
        runner = TaskRunner(task, make_config(tmp_path))

        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert new_ctx.stage == TaskStage.PREPROCESSED
        metas = new_ctx.stage_meta.get(TaskStage.PREPROCESSED.value)
        assert metas
        timing_s = metas[-1].get("timing_s")
        assert isinstance(timing_s, float)
        assert timing_s >= 0.0

    @pytest.mark.anyio
    async def test_run_one_stage_respects_shared_global_limiter(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset(
            [{"question": "q1", "answer": "a1"}, {"question": "q2", "answer": "a2"}]
        )
        model = MockChatModel(answers={"q1": "a1", "q2": "a2"})
        task = MockTask(dataset=dataset, model=model, name="internal_shared_limiter")
        runner = TaskRunner(task, make_config(tmp_path))
        runner.set_runtime_context(
            shared_global_limiter=anyio.CapacityLimiter(1),
            shared_stage_limiters={},
            progress_position=0,
            shared_global_limit=1,
            shared_stage_limits={},
        )

        in_flight = 0
        max_in_flight = 0

        async def _fake_execute(_ctx, _compute_send, _action):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await anyio.sleep(0.02)
            in_flight -= 1

        monkeypatch.setattr(runner, "_execute_stage_logic", _fake_execute)

        ctx1 = task.make_context(0, {"question": "q1", "answer": "a1"})
        ctx2 = task.make_context(1, {"question": "q2", "answer": "a2"})

        send, recv = anyio.create_memory_object_stream[TaskContext](2)
        async with send, recv, anyio.create_task_group() as tg:
            tg.start_soon(runner._run_one_stage, ctx1, send)
            tg.start_soon(runner._run_one_stage, ctx2, send)

        assert max_in_flight == 1

    @pytest.mark.anyio
    async def test_execute_stage_logic_infer_passes_ctx_and_records_usage(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_infer")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_preprocessed(
            "q"
        )

        captured_ctx: dict[str, object] = {}

        async def _infer(pre, passed_ctx):
            captured_ctx["ctx"] = passed_ctx
            return await model.agenerate(pre)

        monkeypatch.setattr(task, "infer", _infer)
        record_usage = MagicMock()
        monkeypatch.setattr(runner._profiler, "record_model_usage", record_usage)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.INFER)
            new_ctx = await recv.receive()

        assert captured_ctx["ctx"] is ctx
        assert new_ctx.stage == TaskStage.INFERRED
        infer_meta = new_ctx.stage_meta[TaskStage.INFERRED.value][-1]
        assert 0.0 <= infer_meta["timing_s"] < 5.0
        model_calls = infer_meta.get("model_calls", [])
        assert model_calls
        assert model_calls[0]["usage"]["total_tokens"] == 12

        record_usage.assert_called_once()
        args = record_usage.call_args.args
        kwargs = record_usage.call_args.kwargs
        assert args[0]["total_tokens"] == 12
        assert kwargs["stage_name"] == TaskStage.INFERRED.value

    @pytest.mark.anyio
    async def test_execute_stage_logic_postprocess_passes_ctx_and_records_meta(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_post")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_inferred("a")

        captured_ctx: dict[str, object] = {}

        async def _postprocess(infer_result, passed_ctx):
            captured_ctx["ctx"] = passed_ctx
            return str(infer_result)

        monkeypatch.setattr(task, "postprocess", _postprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.POSTPROCESS)
            new_ctx = await recv.receive()

        assert captured_ctx["ctx"] is ctx
        assert new_ctx.stage == TaskStage.POSTPROCESSED
        assert TaskStage.POSTPROCESSED.value in new_ctx.stage_meta
        assert new_ctx.stage_meta[TaskStage.POSTPROCESSED.value][-1]["timing_s"] >= 0.0

    @pytest.mark.anyio
    async def test_execute_stage_logic_feedback_hits_iteration_limit(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_feedback")
        runner = TaskRunner(task, make_config(tmp_path, max_iterations=1))
        ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_postprocessed(
            "x"
        )

        async def _feedback(_post, passed_ctx):
            assert passed_ctx is ctx
            return False, {"ok": False}

        monkeypatch.setattr(task, "feedback", _feedback)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.FEEDBACK)
            new_ctx = await recv.receive()

        assert new_ctx.stage == TaskStage.FAILED
        assert new_ctx.error_action is None
        assert new_ctx.error_reason == "iteration_limit"
        assert new_ctx.error_msg == "Max iterations 1 reached"
        assert TaskStage.FEEDBACK.value in new_ctx.stage_meta

    @pytest.mark.anyio
    async def test_execute_stage_logic_feedback_allows_boundary_iteration(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(
            dataset=dataset,
            model=model,
            name="internal_feedback_boundary",
        )
        runner = TaskRunner(task, make_config(tmp_path, max_iterations=2))
        ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_postprocessed(
            "a"
        )

        async def _feedback(_post, _ctx):
            return False, {"continue": True}

        monkeypatch.setattr(task, "feedback", _feedback)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.FEEDBACK)
            new_ctx = await recv.receive()

        assert new_ctx.stage == TaskStage.INITIAL
        assert new_ctx.iteration == 1

    @pytest.mark.anyio
    async def test_execute_stage_logic_non_model_list_uses_generic_meta_path(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_non_model_list")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        async def _preprocess(_raw, _ctx):
            return ["x", "y"]

        monkeypatch.setattr(task, "preprocess", _preprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert new_ctx.preprocess_result == ["x", "y"]
        meta = new_ctx.stage_meta[TaskStage.PREPROCESSED.value][-1]
        assert "model_calls" not in meta

    @pytest.mark.anyio
    async def test_execute_stage_logic_list_model_output_records_timing_and_usage_meta(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_list_model_output")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"}).to_preprocessed(
            "q"
        )

        async def _infer(pre, _ctx):
            return [await model.agenerate(pre), await model.agenerate(pre)]

        monkeypatch.setattr(task, "infer", _infer)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.INFER)
            new_ctx = await recv.receive()

        infer_meta = new_ctx.stage_meta[TaskStage.INFERRED.value][-1]
        assert isinstance(infer_meta["timing_s"], float)
        assert infer_meta["timing_s"] >= 0.0
        assert len(infer_meta["model_calls"]) == 2

    @pytest.mark.anyio
    async def test_execute_stage_logic_taskstageoutput_meta_and_hook_contract(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        observed: dict[str, object] = {}

        def _hook(val, _stage, _ctx):
            observed["hook_val"] = val
            return {"env": {"hook_key": "ok"}}

        task = MockTask(dataset=dataset, model=model, name="internal_stage_output_meta")
        runner = TaskRunner(
            task,
            make_config(
                tmp_path,
                stage_meta_hook=_hook,
            ),
        )
        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        stage_output = TaskStageOutput("q", meta={"extra": {"from_output": True}})

        async def _preprocess(_raw, _ctx):
            return stage_output

        monkeypatch.setattr(task, "preprocess", _preprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert observed["hook_val"] is stage_output
        pre_meta = new_ctx.stage_meta[TaskStage.PREPROCESSED.value][-1]
        assert pre_meta["extra"] == {"from_output": True}
        assert pre_meta["env"] == {"hook_key": "ok"}

    @pytest.mark.anyio
    async def test_execute_stage_logic_exception_path_preserves_failure_metadata(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_exception")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        captured_ctx: dict[str, object] = {}

        async def _preprocess(_raw, passed_ctx):
            captured_ctx["ctx"] = passed_ctx
            raise RuntimeError("boom")

        monkeypatch.setattr(task, "preprocess", _preprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert captured_ctx["ctx"] is ctx
        assert new_ctx.stage == TaskStage.FAILED
        assert new_ctx.error_action == TaskAction.PREPROCESS
        assert new_ctx.error_reason == "exception::RuntimeError"
        assert new_ctx.error_msg == "boom"

    @pytest.mark.anyio
    async def test_the_failure_line_names_the_recorded_reason(
        self, tmp_path, monkeypatch
    ):
        """#304: the line names the reason; the traceback follows it."""
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_log")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        async def _feedback(_post, _ctx):
            raise RuntimeError("judge reply did not parse\nraw: <garbage>")

        monkeypatch.setattr(task, "feedback", _feedback)

        records: list[str] = []
        # The production format, so a regression in `_format` fails here too.
        sink_id = logger.add(records.append, format=logging_mod._format, level="ERROR")
        try:
            send, recv = anyio.create_memory_object_stream[TaskContext](1)
            async with send, recv:
                await runner._execute_stage_logic(ctx, send, TaskAction.FEEDBACK)
                new_ctx = await recv.receive()
        finally:
            logger.remove(sink_id)

        assert new_ctx.error_msg == "judge reply did not parse\nraw: <garbage>"
        [line] = records
        first, _, rest = line.partition("\n")
        assert first.endswith(
            f"Stage {TaskAction.FEEDBACK} failed for 0: "
            "exception::RuntimeError: judge reply did not parse"
        )
        assert "Traceback (most recent call last)" in rest
        assert "RuntimeError: judge reply did not parse" in rest

    @pytest.mark.anyio
    async def test_a_non_retriable_error_records_the_reason_the_loader_honours(
        self, tmp_path, monkeypatch
    ):
        """The declaration is the exception *type*, not its name.

        `core` cannot enumerate task exception classes, so the runner tests
        `isinstance` and records one fixed reason -- the one in
        `ERROR_REASONS_NON_RETRIABLE`, so the loader leaves the sample FAILED on
        resume instead of re-inferring a deterministic miss. The message still
        carries the detail, which is why the class name is not in the reason.
        """
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_nonretry")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"})

        class _Subclass(NonRetriableSampleError):
            pass

        async def _preprocess(_raw, _ctx):
            raise _Subclass("gold will not parse")

        monkeypatch.setattr(task, "preprocess", _preprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert new_ctx.stage == TaskStage.FAILED
        # A subclass counts, and the reason is not `exception::_Subclass`.
        assert new_ctx.error_reason == NON_RETRIABLE_REASON
        assert new_ctx.error_reason in ERROR_REASONS_NON_RETRIABLE
        assert new_ctx.error_msg == "gold will not parse"

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("httpx_error", "phase"),
        [
            (httpx.ConnectTimeout, "connect"),
            (httpx.ReadTimeout, "read"),
            (httpx.WriteTimeout, "write"),
            (httpx.PoolTimeout, "pool"),
        ],
    )
    async def test_a_client_timeout_records_its_phase_in_error_msg(
        self, tmp_path, monkeypatch, httpx_error, phase
    ):
        """The SDK's message is one string for every phase; the phase is not.

        Raised as the SDK raises it -- ``APITimeoutError`` *from* the httpx
        error -- so the phase is only reachable through the cause chain.
        """
        dataset = MockDataset([{"question": "q", "answer": "a"}])
        model = MockChatModel(answers={"q": "a"})
        task = MockTask(dataset=dataset, model=model, name="internal_stage_timeout")
        runner = TaskRunner(task, make_config(tmp_path))
        ctx = task.make_context(0, {"question": "q", "answer": "a"})
        request = httpx.Request("POST", "http://127.0.0.1:30000/v1/chat/completions")

        async def _preprocess(_raw, _ctx):
            try:
                raise httpx_error("timed out", request=request)
            except httpx.TimeoutException as err:
                raise openai.APITimeoutError(request=request) from err

        monkeypatch.setattr(task, "preprocess", _preprocess)

        send, recv = anyio.create_memory_object_stream[TaskContext](1)
        async with send, recv:
            await runner._execute_stage_logic(ctx, send, TaskAction.PREPROCESS)
            new_ctx = await recv.receive()

        assert new_ctx.error_reason == "exception::APITimeoutError"
        assert new_ctx.error_msg == f"Request timed out. (timeout phase: {phase})"


class TestRunnerInterruptHandling:
    @pytest.mark.anyio
    async def test_keyboard_interrupt_flushes_and_returns_none(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="interrupt_test")
        config = make_config(tmp_path, detect_anomalies=False)
        runner = TaskRunner(task, config)

        task_setup = AsyncMock(side_effect=KeyboardInterrupt)
        task_shutdown = AsyncMock(return_value=None)
        saver_flush = AsyncMock(return_value=None)

        monkeypatch.setattr(task, "setup", task_setup)
        monkeypatch.setattr(task, "shutdown", task_shutdown)
        monkeypatch.setattr(runner._saver, "flush", saver_flush)

        report = await runner.arun()

        assert report is None
        saver_flush.assert_awaited_once()
        task_shutdown.assert_awaited_once()

    @pytest.mark.anyio
    async def test_keyboard_interrupt_closes_progress_if_initialized(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="interrupt_with_progress")
        config = make_config(tmp_path, detect_anomalies=False)
        runner = TaskRunner(task, config)

        task_setup = AsyncMock(return_value=None)
        task_shutdown = AsyncMock(return_value=None)
        saver_flush = AsyncMock(return_value=None)
        load_initial_state = AsyncMock(return_value={})
        hydrate = AsyncMock(return_value=None)
        # Trigger interrupt late in the run, after progress is initialized.
        task_report = AsyncMock(side_effect=KeyboardInterrupt)
        progress_closed: list[object] = []

        monkeypatch.setattr(task, "setup", task_setup)
        monkeypatch.setattr(task, "shutdown", task_shutdown)
        monkeypatch.setattr(task, "report", task_report)
        monkeypatch.setattr(runner._saver, "flush", saver_flush)
        monkeypatch.setattr(runner._loader, "load_initial_state", load_initial_state)
        monkeypatch.setattr(runner._loader, "hydrate", hydrate)

        async def _close_progress(self):
            progress_closed.append(self)

        monkeypatch.setattr(
            "sieval.core.runners.runner.TaskProgress.aclose",
            _close_progress,
        )

        report = await runner.arun()

        assert report is None
        assert len(progress_closed) == 1

    @pytest.mark.anyio
    async def test_keyboard_interrupt_with_anomaly_detection(
        self, tmp_path, monkeypatch
    ):
        """
        Interrupt with detect_anomalies=True writes anomalies.json.
        """
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="interrupt_anomaly_test")
        config = make_config(tmp_path, detect_anomalies=True)
        runner = TaskRunner(task, config)

        task_setup = AsyncMock(side_effect=KeyboardInterrupt)
        task_shutdown = AsyncMock(return_value=None)
        saver_flush = AsyncMock(return_value=None)
        anomaly_save = AsyncMock(return_value=None)

        monkeypatch.setattr(task, "setup", task_setup)
        monkeypatch.setattr(task, "shutdown", task_shutdown)
        monkeypatch.setattr(runner._saver, "flush", saver_flush)
        monkeypatch.setattr(
            runner._anomaly_detector,
            "write",
            anomaly_save,
        )

        report = await runner.arun()

        assert report is None
        saver_flush.assert_awaited_once()
        anomaly_save.assert_awaited_once()
        anomaly_call = anomaly_save.await_args
        assert anomaly_call is not None
        assert anomaly_call.args[0] == {}
        assert anomaly_call.args[1] == task.name

    @pytest.mark.anyio
    async def test_keyboard_interrupt_flush_failure_is_non_fatal(
        self, tmp_path, monkeypatch
    ):
        """
        If flush raises during interrupt handling,
        the error is caught and None is returned.
        """
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="interrupt_flush_fail_test")
        config = make_config(tmp_path, detect_anomalies=False)
        runner = TaskRunner(task, config)

        task_setup = AsyncMock(side_effect=KeyboardInterrupt)
        task_shutdown = AsyncMock(return_value=None)
        saver_flush = AsyncMock(side_effect=RuntimeError("disk full"))

        monkeypatch.setattr(task, "setup", task_setup)
        monkeypatch.setattr(task, "shutdown", task_shutdown)
        monkeypatch.setattr(runner._saver, "flush", saver_flush)

        # Should not raise even when flush fails
        report = await runner.arun()

        assert report is None
        saver_flush.assert_awaited_once()


class TestRunnerAnomalyReporting:
    @pytest.mark.anyio
    async def test_completion_anomaly_report_uses_final_and_failed_counts(
        self, tmp_path, monkeypatch
    ):
        dataset = MockDataset()
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=dataset, model=model, name="completion_anomaly_test")
        config = make_config(tmp_path, detect_anomalies=True)
        runner = TaskRunner(task, config)

        anomaly_save = AsyncMock(return_value=None)
        aggregate_stage_timings = MagicMock()
        aggregate_token_usage = MagicMock()
        monkeypatch.setattr(
            runner._anomaly_detector,
            "write",
            anomaly_save,
        )
        monkeypatch.setattr(
            runner._profiler,
            "aggregate_stage_timings",
            aggregate_stage_timings,
        )
        monkeypatch.setattr(
            runner._profiler,
            "aggregate_token_usage",
            aggregate_token_usage,
        )

        report = await runner.arun()

        assert report["accuracy"] == 1.0
        assert report["total"] == 3
        aggregate_stage_timings.assert_called_once_with(runner._contexts)
        aggregate_token_usage.assert_called_once_with(runner._contexts)
        anomaly_save.assert_awaited_once()
        anomaly_call = anomaly_save.await_args
        assert anomaly_call is not None
        assert anomaly_call.args[0] == runner._anomaly_results
        assert anomaly_call.args[1] == task.name
        assert report["sieval"] == {
            "total": 3,
            "final": 3,
            "failed": 0,
            "failed_by": {},
            "anomalies": 0,
            "context_overflow": 0,
            "budget_clamped": 0,
        }


class _StagedFailureTask(MockTask):
    """Fails each sample in the stage its ``fail`` field names."""

    async def preprocess(self, raw, ctx):
        if raw.get("fail") == "preprocess":
            raise ValueError("bad sample")
        return await super().preprocess(raw, ctx)

    async def feedback(self, post, ctx):
        if ctx.raw_sample.get("fail") == "feedback":
            raise NonRetriableSampleError("grader reply did not parse")
        if ctx.raw_sample.get("fail") == "feedback_late" and ctx.iteration == 1:
            raise RuntimeError("second pass")
        if ctx.raw_sample.get("fail") == "feedback_late":
            return False, {"correct": False, "predicted": post}
        return await super().feedback(post, ctx)


def _report_counts(runner: TaskRunner) -> dict:
    return orjson.loads((runner.root_dir / "report.json").read_bytes())["sieval"]


class TestFailedBy:
    """``report.json`` ``sieval.failed_by``: failed samples by stage and reason."""

    @pytest.mark.anyio
    async def test_failures_are_keyed_by_stage_then_reason(self, tmp_path):
        samples = [
            {"question": "q0", "answer": "a", "fail": "preprocess"},
            {"question": "q1", "answer": "a", "fail": "feedback"},
            {"question": "q2", "answer": "a", "fail": "feedback"},
            {"question": "q3", "answer": "a", "fail": "feedback_late"},
            {"question": "q4", "answer": "a"},
        ]
        model = MockChatModel(answers={f"q{i}": "a" for i in range(5)})
        task = _StagedFailureTask(
            dataset=MockDataset(samples), model=model, name="failed_by_stages"
        )
        runner = TaskRunner(task, make_config(tmp_path, max_iterations=3))

        await runner.arun()

        counts = _report_counts(runner)
        assert counts["failed"] == 4
        # The sample that failed on its second iteration counts once.
        assert counts["failed_by"] == {
            "feedback": {"exception::RuntimeError": 1, NON_RETRIABLE_REASON: 2},
            "preprocess": {"exception::ValueError": 1},
        }
        assert sum(n for r in counts["failed_by"].values() for n in r.values()) == 4

    @pytest.mark.anyio
    async def test_a_limit_the_runner_imposes_has_no_stage(self, tmp_path):
        task = MockIterativeTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="failed_by_iteration_limit",
        )
        runner = TaskRunner(task, make_config(tmp_path, max_iterations=1))

        await runner.arun()

        assert _report_counts(runner)["failed_by"] == {"runner": {"iteration_limit": 3}}

    @pytest.mark.anyio
    async def test_a_resume_counts_what_is_failed_now(self, tmp_path):
        result_dir = str(tmp_path / "failed_by_resume")
        first = TaskRunner(
            MockTask(
                dataset=MockDataset(),
                model=MockAlwaysFailModel(),
                name="failed_by_resume",
            ),
            make_config(tmp_path, result_dir=result_dir, max_retries=0),
        )
        await first.arun()
        [infer] = _report_counts(first)["failed_by"]["infer"].values()
        assert infer == 3

        second = TaskRunner(
            MockTask(
                dataset=MockDataset(),
                model=MockChatModel(answers=DEFAULT_ANSWERS),
                name="failed_by_resume",
            ),
            make_config(tmp_path, result_dir=result_dir, resume=True, max_retries=0),
        )
        await second.arun()

        assert _report_counts(second)["failed_by"] == {"runner": {"retry_limit": 3}}

    @pytest.mark.anyio
    async def test_a_resume_keeps_the_recorded_reason_of_a_terminal_failure(
        self, tmp_path
    ):
        result_dir = str(tmp_path / "failed_by_kept")
        samples = [
            {"question": "q0", "answer": "a", "fail": "feedback"},
            {"question": "q1", "answer": "a"},
        ]
        for resume in (False, True):
            runner = TaskRunner(
                _StagedFailureTask(
                    dataset=MockDataset(samples),
                    model=MockChatModel(answers={"q0": "a", "q1": "a"}),
                    name="failed_by_kept",
                ),
                make_config(tmp_path, result_dir=result_dir, resume=resume),
            )
            await runner.arun()

            assert _report_counts(runner)["failed_by"] == {
                "feedback": {NON_RETRIABLE_REASON: 1}
            }

    def test_a_failure_recorded_without_a_reason_is_unknown(self):
        ctx = TaskContext(sample_id=0, raw_sample=None)
        fails = [
            replace(ctx, stage=TaskStage.FAILED, error_action=TaskAction.INFER),
            replace(ctx, stage=TaskStage.FAILED),
        ]
        assert _failed_by(fails) == {
            "infer": {"unknown": 1},
            "runner": {"unknown": 1},
        }


class TestLazyContextCreation:
    """Tests for deferred/on-demand context creation from dataset."""

    @pytest.mark.anyio
    async def test_contexts_not_eagerly_populated_at_init(self, tmp_path, monkeypatch):
        """Runner should not iterate entire dataset at startup.

        After arun completes, all contexts should exist, but the dataset's
        test_set should not be enumerated in a single eager loop before
        execution begins. We verify by intercepting make_context calls and
        checking they happen during the seed/dispatch phase (after hydrate),
        not during the old eager loop.
        """
        samples = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+3?", "answer": "5"},
            {"question": "What is 10-7?", "answer": "3"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(
            answers={
                "What is 1+1?": "2",
                "What is 2+3?": "5",
                "What is 10-7?": "3",
            }
        )
        task = MockTask(dataset=dataset, model=model, name="lazy_ctx")
        runner = TaskRunner(task, make_config(tmp_path))

        # Track make_context calls — these should only be called during
        # the seed loop (on-demand), not during an eager enumerate loop.
        make_context_ids: list[int] = []
        original_make_context = task.make_context

        def tracking_make_context(sample_id, raw=None):
            make_context_ids.append(sample_id)
            return original_make_context(sample_id, raw)

        monkeypatch.setattr(task, "make_context", tracking_make_context)

        report = await runner.arun()

        # Functional correctness: all samples processed
        assert report["accuracy"] == 1.0
        assert report["total"] == 3

        # All contexts should be populated after execution
        assert len(runner._contexts) == 3

        # Verify: make_context was called 3 times (once per sample, on-demand)
        assert len(make_context_ids) == 3
        assert set(make_context_ids) == {0, 1, 2}

    @pytest.mark.anyio
    async def test_total_samples_matches_dataset_size(self, tmp_path):
        """_total_samples should equal the dataset test_set length."""
        samples = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(default_answer="a1")
        task = MockTask(dataset=dataset, model=model, name="total_samples")
        runner = TaskRunner(task, make_config(tmp_path))

        await runner.arun()

        assert runner._total_samples == 2

    @pytest.mark.anyio
    async def test_total_samples_with_resume_includes_all(self, tmp_path, monkeypatch):
        """When resuming, _total_samples should be max(resumed, dataset_size)."""
        samples = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
            {"question": "q3", "answer": "a3"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(default_answer="a1")
        task = MockTask(dataset=dataset, model=model, name="total_resume")
        runner = TaskRunner(task, make_config(tmp_path))

        # Simulate: sample 0 already completed on disk
        resumed_ctx = (
            task.make_context(0, samples[0])
            .to_preprocessed("q1")
            .to_inferred(await model.agenerate("q1"))
            .to_postprocessed("a1")
            .to_feedback({"correct": True, "predicted": "a1"})
            .to_final()
        )

        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={0: resumed_ctx}),
        )
        monkeypatch.setattr(
            runner._loader,
            "load_cached_report",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        await runner.arun()

        # total_samples should be 3 (dataset size), not 1 (resumed count)
        assert runner._total_samples == 3

    @pytest.mark.anyio
    async def test_pending_ids_excludes_resumed_samples(self, tmp_path, monkeypatch):
        """Samples already in _contexts from resume should not be re-created."""
        samples = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(answers={"q1": "a1", "q2": "a2"})
        task = MockTask(dataset=dataset, model=model, name="pending_ids")
        runner = TaskRunner(task, make_config(tmp_path))

        # Sample 0 resumed from disk (not yet terminal, needs re-execution)
        resumed_ctx = TaskContext(sample_id=0, raw_sample=None)

        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={0: resumed_ctx}),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        # Track make_context calls to see which sample IDs are created fresh
        created_ids: list[int] = []
        original_make_context = task.make_context

        def tracking_make_context(sample_id, raw=None):
            created_ids.append(sample_id)
            return original_make_context(sample_id, raw)

        monkeypatch.setattr(task, "make_context", tracking_make_context)

        report = await runner.arun()
        assert report["total"] == 2

        # Sample 1 should be created fresh via make_context,
        # Sample 0 should NOT be re-created (it was resumed)
        assert 1 in created_ids
        assert 0 not in created_ids

    @pytest.mark.anyio
    async def test_resume_all_terminal_early_exit_with_total_samples(
        self, tmp_path, monkeypatch
    ):
        """Early exit should work when all resumed samples are terminal,
        even if _contexts doesn't include pending samples yet."""
        samples = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
        ]
        dataset = MockDataset(samples)
        model = MockChatModel(answers={"q1": "a1", "q2": "a2"})
        task = MockTask(dataset=dataset, model=model, name="early_exit")
        runner = TaskRunner(task, make_config(tmp_path))

        # Both samples already FINAL on disk
        ctx0 = (
            task.make_context(0, samples[0])
            .to_preprocessed("q1")
            .to_inferred(await model.agenerate("q1"))
            .to_postprocessed("a1")
            .to_feedback({"correct": True, "predicted": "a1"})
            .to_final()
        )
        ctx1 = (
            task.make_context(1, samples[1])
            .to_preprocessed("q2")
            .to_inferred(await model.agenerate("q2"))
            .to_postprocessed("a2")
            .to_feedback({"correct": True, "predicted": "a2"})
            .to_final()
        )

        monkeypatch.setattr(
            runner._loader,
            "load_cached_report",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            runner._loader,
            "load_initial_state",
            AsyncMock(return_value={0: ctx0, 1: ctx1}),
        )
        monkeypatch.setattr(runner._loader, "hydrate", AsyncMock(return_value=None))

        report = await runner.arun()
        assert report["total"] == 2
        assert runner._total_samples == 2


class TestResumeVersionGate:
    @pytest.mark.anyio
    async def test_incompatible_version_blocks_resume(self, tmp_path):
        result_dir = str(tmp_path / "gated")
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name="gate_block")
        await TaskRunner(task, make_config(tmp_path, result_dir=result_dir)).arun()

        # Tamper meta.json to a result schema version this build does not write.
        (Path(result_dir) / "meta.json").write_bytes(
            orjson.dumps(
                {
                    "version": "999.0.0",
                    "result_schema_version": 999,
                    "deterministic": False,
                }
            )
        )

        task2 = MockTask(dataset=MockDataset(), model=model, name="gate_block")
        with pytest.raises(ResumeVersionError):
            TaskRunner(task2, make_config(tmp_path, result_dir=result_dir, resume=True))

    @pytest.mark.anyio
    async def test_same_version_resume_allowed(self, tmp_path):
        result_dir = str(tmp_path / "same")
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name="gate_ok")
        await TaskRunner(task, make_config(tmp_path, result_dir=result_dir)).arun()

        task2 = MockTask(dataset=MockDataset(), model=model, name="gate_ok")
        runner2 = TaskRunner(
            task2, make_config(tmp_path, result_dir=result_dir, resume=True)
        )  # meta.json holds the current version -> EXACT -> no raise
        assert runner2._resumed_from_existing


class TestReportVersions:
    @pytest.mark.anyio
    async def test_report_includes_current_version(self, tmp_path):
        from sieval import __version__

        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name="ver_report")
        runner = TaskRunner(task, make_config(tmp_path))
        report = await runner.arun()

        assert report["sieval_versions"] == [__version__]
        saved = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert saved["sieval_versions"] == [__version__]

    @pytest.mark.anyio
    async def test_non_dict_report_not_injected(self, tmp_path):
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = ListReportTask(dataset=MockDataset(), model=model, name="listrep")
        report = await TaskRunner(task, make_config(tmp_path)).arun()

        assert report == ["not", "a", "dict"]  # unchanged, no crash

    @pytest.mark.anyio
    async def test_none_report_not_saved(self, tmp_path):
        # A task returning None must skip save_report entirely: no report.json
        # is written and arun returns None. Guards the `report is None` branch
        # (removing it would serialize `null` to report.json).
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = NoneReportTask(dataset=MockDataset(), model=model, name="nonerep")
        runner = TaskRunner(task, make_config(tmp_path))
        report = await runner.arun()

        assert report is None
        assert not (runner.root_dir / "report.json").exists()


class UndeclaredIntervalTask(MockTask):
    """Publishes an interval with nothing saying which population it is over.

    The shape a plain ``|`` between two interval-bearing fragments produces: the
    intervals are all there, one fragment's ``ci95_units`` replaced the other's.
    No source scan can catch it -- a per-metric interval key is built from a
    metric name -- so the runner is the last place it can be caught at all.
    """

    async def report(self, finals, fails):
        return {
            "score": 50.0,
            "accuracy": 50.0,
            "score_key": "accuracy",
            "score_ci95": [30.0, 70.0],
            "accuracy_ci95": [30.0, 70.0],
            "n_problems": float(len(finals) + len(fails)),
            "ci95_units": {"score": "n_problems"},
        }


class UnresolvableUnitTask(MockTask):
    """Declares an interval over a population key the report does not write."""

    async def report(self, finals, fails):
        return {
            "score": 50.0,
            "score_key": "score",
            "score_ci95": [30.0, 70.0],
            "ci95_units": {"score": "n_versions"},
        }


class DeclaredIntervalTask(MockTask):
    """The same report, whole: every interval declared, every unit present."""

    async def report(self, finals, fails):
        return {
            "score": 50.0,
            "accuracy": 50.0,
            "score_key": "accuracy",
            "score_ci95": [30.0, 70.0],
            "accuracy_ci95": [30.0, 70.0],
            "n_problems": float(len(finals) + len(fails)),
            "ci95_units": {"score": "n_problems", "accuracy": "n_problems"},
        }


class TestReportIntervalDeclarations:
    """The run refuses a report whose intervals cannot be read -- after saving it.

    `check_preflight.py` can only see that `ci95_units` EXISTS: the per-metric
    keys are built from metric names, so its static key set is neither a subset
    nor a superset of the runtime one. Completeness is checked here instead.
    """

    @pytest.mark.anyio
    async def test_an_undeclared_interval_fails_the_run(self, tmp_path):
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = UndeclaredIntervalTask(dataset=MockDataset(), model=model, name="undecl")
        runner = TaskRunner(task, make_config(tmp_path))

        with pytest.raises(ValueError, match="accuracy_ci95"):
            await runner.arun()

        # SAVED FIRST, then refused: a finished run's artifacts are worth keeping,
        # and the undeclared key is in them for whoever reads the failure.
        saved = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert saved["accuracy_ci95"] == [30.0, 70.0]
        assert saved["sieval_versions"] == [__version__]

    @pytest.mark.anyio
    async def test_a_unit_the_report_does_not_write_fails_the_run(self, tmp_path):
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = UnresolvableUnitTask(dataset=MockDataset(), model=model, name="nounit")
        runner = TaskRunner(task, make_config(tmp_path))

        with pytest.raises(ValueError, match="n_versions"):
            await runner.arun()
        assert (runner.root_dir / "report.json").exists()

    @pytest.mark.anyio
    async def test_a_complete_declaration_passes(self, tmp_path):
        # The discriminating half: the same two intervals, declared, must not
        # raise -- otherwise the guard above would pass on any report at all.
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = DeclaredIntervalTask(dataset=MockDataset(), model=model, name="decl")
        runner = TaskRunner(task, make_config(tmp_path))

        report = await runner.arun()
        assert report["ci95_units"] == {
            "score": "n_problems",
            "accuracy": "n_problems",
        }

    @pytest.mark.anyio
    async def test_a_report_with_no_interval_is_untouched(self, tmp_path):
        # `MockTask` publishes no interval and no declaration: the check has
        # nothing to say, and the nine real reports in that position must not
        # start failing.
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name="nointerval")
        report = await TaskRunner(task, make_config(tmp_path)).arun()

        assert "ci95_units" not in report

    @pytest.mark.anyio
    async def test_the_refusal_still_leaves_the_run_its_anomaly_report(self, tmp_path):
        """Refusing a report must not also cost the run its other artifacts.

        `report.json` being saved before the raise is only half of "a finished
        run's artifacts are worth keeping": raising out of the save aborted the
        rest of `arun`'s finalization, so `anomalies.json` -- written after it --
        never appeared. Which is the file a reader of this very failure would go
        to next. Pinned here because nothing else in the suite runs the guard with
        `detect_anomalies` on.
        """
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = UndeclaredIntervalTask(dataset=MockDataset(), model=model, name="undecl")
        runner = TaskRunner(task, make_config(tmp_path, detect_anomalies=True))

        with pytest.raises(UnreadableIntervalError, match="accuracy_ci95"):
            await runner.arun()

        # Still a ValueError, so anything catching the pre-name shape is unaffected.
        assert issubclass(UnreadableIntervalError, ValueError)
        assert (runner.root_dir / "report.json").exists()
        assert (runner.root_dir / "anomalies.json").exists()


class GenTask(MockTask):
    """A ``gen``-tagged task: the protocol set ``@sieval_task`` synthesizes.

    Set directly rather than by registering a decorated task, so the test does
    not mutate the global registry to obtain one class attribute.
    """

    tags = frozenset({EvalMode.GEN.value, "zero_shot"})


class TruncatingChatModel(MockChatModel):
    """MockChatModel whose generations stop at the token cap, not by choice.

    ``Response`` validates that ``finish_reasons`` aligns with ``texts``, so the
    tuple is rebuilt at the same length rather than replaced by a literal.
    """

    def __init__(self, *args, truncate_for: set[str] | None = None, **kwargs):
        self._truncate_for = truncate_for  # None = every prompt
        super().__init__(*args, **kwargs)

    async def _stub_arun(self, req):
        response = await super()._stub_arun(req)
        if self._truncate_for is not None and prompt_of(req) not in self._truncate_for:
            return response
        return replace(response, finish_reasons=("length",) * len(response.texts))


class TestReportTruncation:
    """`n_truncated` in the report: the count a leaderboard reader can see.

    The per-sample anomaly rule for the same event predates this and is
    unchanged; what these pin is that the count reaches `report.json`, where
    previously a score that a truncation rate explained was indistinguishable
    from one that capability explained.
    """

    @pytest.mark.anyio
    async def test_gen_report_counts_every_truncated_rollout(self, tmp_path):
        model = TruncatingChatModel(answers=DEFAULT_ANSWERS)
        task = GenTask(dataset=MockDataset(), model=model, name="trunc_all")
        runner = TaskRunner(task, make_config(tmp_path))
        report = await runner.arun()

        assert report["n_truncated"] == 3  # all three samples
        assert report["n_scored_rollouts"] == 3
        saved = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert saved["n_truncated"] == 3
        assert saved["n_scored_rollouts"] == 3

    @pytest.mark.anyio
    async def test_counts_only_the_rollouts_that_truncated(self, tmp_path):
        # The number has to move with the run. A count that only ever reads 0 or
        # "all" would pass an all-truncated fixture while measuring nothing.
        model = TruncatingChatModel(
            answers=DEFAULT_ANSWERS, truncate_for={"What is 2+3?"}
        )
        task = GenTask(dataset=MockDataset(), model=model, name="trunc_one")
        report = await TaskRunner(task, make_config(tmp_path)).arun()

        assert report["n_truncated"] == 1
        # The denominator is what makes that a share rather than a bare count:
        # 1 of 3, which is the fact a reader of the score needs.
        assert report["n_scored_rollouts"] == 3

    @pytest.mark.anyio
    async def test_refusal_counts_in_report_and_anomalies(self, tmp_path):
        class RefusingChatModel(MockChatModel):
            async def _stub_arun(self, req):
                response = await super()._stub_arun(req)
                if prompt_of(req) != "What is 2+3?":
                    return response
                return replace(response, texts=("",), finish_reasons=("refusal",))

        task = GenTask(
            dataset=MockDataset(),
            model=RefusingChatModel(answers=DEFAULT_ANSWERS),
            name="anthropic_refusal",
        )
        runner = TaskRunner(task, make_config(tmp_path, detect_anomalies=True))
        report = await runner.arun()

        assert report["n_truncated"] == 1
        assert report["n_scored_rollouts"] == 3
        saved = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert saved["n_truncated"] == 1
        anomalies = orjson.loads((runner.root_dir / "anomalies.json").read_bytes())
        assert _samples_flagged(anomalies, "truncated_output") == 1

    @pytest.mark.anyio
    async def test_google_prompt_block_is_not_candidate_truncation_after_resume(
        self, tmp_path
    ):
        class FilteredChatModel(MockChatModel):
            async def _stub_arun(self, req):
                response = await super()._stub_arun(req)
                prompt = prompt_of(req)
                if prompt == "What is 1+1?":
                    source = "promptFeedback.blockReason"
                elif prompt == "What is 2+3?":
                    source = "candidate.finishReason"
                else:
                    return response
                return replace(
                    response,
                    texts=("",),
                    finish_reasons=("SAFETY",),
                    finish_reason_sources=(source,),
                )

        task = GenTask(
            dataset=MockDataset(),
            model=FilteredChatModel(answers=DEFAULT_ANSWERS),
            name="filtered_google",
        )
        runner = TaskRunner(task, make_config(tmp_path, detect_anomalies=True))
        report = await runner.arun()
        assert report["n_truncated"] == 1
        assert report["n_scored_rollouts"] == 3
        anomalies = orjson.loads((runner.root_dir / "anomalies.json").read_bytes())
        assert _samples_flagged(anomalies, "truncated_output") == 1

        (runner.root_dir / "report.json").unlink()
        resumed_task = GenTask(
            dataset=MockDataset(),
            model=FilteredChatModel(answers=DEFAULT_ANSWERS),
            name="filtered_google",
        )
        resumed = TaskRunner(
            resumed_task,
            replace(
                make_config(tmp_path, detect_anomalies=True),
                result_dir=str(runner.root_dir),
                resume=True,
            ),
        )
        reloaded = await resumed.arun()
        assert reloaded["n_truncated"] == 1
        assert reloaded["n_scored_rollouts"] == 3

    @pytest.mark.anyio
    async def test_clean_gen_run_reports_zero_not_nothing(self, tmp_path):
        # Present-and-zero is the point: it says the run was measured and no
        # rollout was cut short, which an absent key cannot say.
        model = MockChatModel(answers=DEFAULT_ANSWERS)
        task = GenTask(dataset=MockDataset(), model=model, name="trunc_none")
        report = await TaskRunner(task, make_config(tmp_path)).arun()

        assert report["n_truncated"] == 0
        assert report["n_scored_rollouts"] == 3

    @pytest.mark.anyio
    async def test_non_gen_task_omits_the_key(self, tmp_path):
        # The ppl/clp shape: every call here finishes `length`, and a task that
        # infers at max_tokens=1 finishes that way by construction. Reporting 0%
        # would be false and 100% would be meaningless, so the key is omitted --
        # `sieval_versions`, which is protocol-independent, still lands.
        model = TruncatingChatModel(answers=DEFAULT_ANSWERS)
        task = MockTask(dataset=MockDataset(), model=model, name="trunc_nongen")
        runner = TaskRunner(task, make_config(tmp_path))
        report = await runner.arun()

        assert "n_truncated" not in report
        assert "n_scored_rollouts" not in report
        saved = orjson.loads((runner.root_dir / "report.json").read_bytes())
        assert "n_truncated" not in saved
        assert "n_scored_rollouts" not in saved
        assert saved["sieval_versions"] == [__version__]

    @pytest.mark.anyio
    async def test_resume_without_recorded_meta_omits_rather_than_undercounts(
        self, tmp_path
    ):
        # `record_meta=False` persists no stage_meta, so a resume hydrates finals
        # with none and the reasons cannot be re-read. Reducing that to 0 would
        # report a clean run for a lane that truncated every rollout -- wrong in
        # the safe-looking direction, which is exactly what this key exists to
        # stop. `sieval_versions` says the same thing in band with "unknown"; a
        # count has no such value, so the pair is omitted.
        model = TruncatingChatModel(answers=DEFAULT_ANSWERS)
        task = GenTask(dataset=MockDataset(), model=model, name="trunc_resume")
        first = TaskRunner(task, make_config(tmp_path, record_meta=False))
        assert (await first.arun())["n_truncated"] == 3
        root = first.root_dir

        # Drop the cached report so the resume recomputes from the disk records
        # rather than short-circuiting on the saved artifact.
        (root / "report.json").unlink()

        resumed_task = GenTask(
            dataset=MockDataset(),
            model=TruncatingChatModel(answers=DEFAULT_ANSWERS),
            name="trunc_resume",
        )
        resumed = TaskRunner(
            resumed_task,
            replace(
                make_config(tmp_path, record_meta=False),
                result_dir=str(root),
                resume=True,
            ),
        )
        report = await resumed.arun()

        assert "n_truncated" not in report
        assert "n_scored_rollouts" not in report
        assert report["sieval_versions"] == ["unknown"]
        saved = orjson.loads((resumed.root_dir / "report.json").read_bytes())
        assert "n_truncated" not in saved

    @pytest.mark.anyio
    async def test_default_resume_still_counts(self, tmp_path):
        # The omission above must be scoped to the unmeasurable case: under the
        # default config the hydrated stage_meta survives, so a resume reports
        # the same count as the original run rather than dropping the key.
        model = TruncatingChatModel(answers=DEFAULT_ANSWERS)
        task = GenTask(dataset=MockDataset(), model=model, name="trunc_resume_ok")
        first = TaskRunner(task, make_config(tmp_path))
        assert (await first.arun())["n_truncated"] == 3
        root = first.root_dir
        (root / "report.json").unlink()

        resumed_task = GenTask(
            dataset=MockDataset(),
            model=TruncatingChatModel(answers=DEFAULT_ANSWERS),
            name="trunc_resume_ok",
        )
        report = await TaskRunner(
            resumed_task,
            replace(make_config(tmp_path), result_dir=str(root), resume=True),
        ).arun()

        assert report["n_truncated"] == 3
        assert report["n_scored_rollouts"] == 3


class TestRequestLogWiring:
    """The runner's side of ``requests.jsonl``; the wire is in integration."""

    @pytest.mark.anyio
    async def test_a_failed_write_never_fails_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = MockTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="requests_full_disk",
        )
        runner = TaskRunner(task, make_config(tmp_path))
        flush = AsyncMock(side_effect=OSError("No space left on device"))
        monkeypatch.setattr(TaskRequestLog, "flush", flush)

        report = await runner.arun()

        assert report["accuracy"] == 1.0
        assert flush.await_count > 0

    @pytest.mark.anyio
    async def test_judges_that_cannot_be_read_still_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = MockTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="requests_no_judges",
        )
        monkeypatch.setattr(
            task, "judge_models", MagicMock(side_effect=TypeError("bad judge"))
        )
        runner = TaskRunner(task, make_config(tmp_path))

        await runner.arun()

        log = runner._request_log
        assert isinstance(log, TaskRequestLog)
        assert log.role_of(task.model.meta()) == "subject"

    @pytest.mark.anyio
    async def test_record_requests_off_opens_no_log(self, tmp_path: Path) -> None:
        task = MockTask(
            dataset=MockDataset(),
            model=MockChatModel(answers=DEFAULT_ANSWERS),
            name="requests_off",
        )
        runner = TaskRunner(task, make_config(tmp_path, record_requests=False))

        await runner.arun()

        assert runner._request_log is None
        assert not (runner.root_dir / "requests.jsonl").exists()


@pytest.mark.anyio
async def test_slow_feedback_bounds_new_inference(tmp_path):
    entered = []
    release = anyio.Event()
    blocked = anyio.Event()

    class Slow(MockTask):
        async def infer(self, pre, ctx):
            entered.append(ctx.sample_id)
            return await super().infer(pre, ctx)

        async def feedback(self, post, ctx):
            blocked.set()
            await release.wait()
            return await super().feedback(post, ctx)

    task = Slow(
        dataset=MockDataset(), model=MockChatModel(answers=DEFAULT_ANSWERS), name="slow"
    )
    runner = TaskRunner(task, make_config(tmp_path, concurrency_limit=2))
    runner._stream_buffer_capacity = 1
    async with anyio.create_task_group() as group:
        group.start_soon(runner.arun)
        await blocked.wait()
        await anyio.wait_all_tasks_blocked()
        assert len(entered) == 1
        release.set()
    assert len(entered) == 3
