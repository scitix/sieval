"""Rebuild the actual requests of single-call tasks across a recorded resume.

AI-Generated Code - GPT-6 (OpenAI)
"""

import json
import sqlite3
from unittest.mock import AsyncMock

import pytest

from sieval import tasks
from sieval.core.runners import MultiTaskRunner, TaskRunner
from sieval.datasets import HLEDataset
from tests.conftest import (
    MockChatModel,
    MockCountingChatModel,
    MockDataset,
    MockGenModel,
    make_config,
)


def _schema(description: str) -> str:
    return json.dumps(
        [
            {
                "name": "run",
                "description": description,
                "parameters": {"type": "dict", "properties": {}, "required": []},
            }
        ]
    )


async def _record(root, task):
    # Stop before grading so no external service or optional parser is needed.
    runner = MultiTaskRunner(result_dir=str(root), stop_after="inference")
    runner.add_task(task, make_config(root, result_dir=None))
    assert await runner.arun() == {task.name: {"stopped_after": "inference"}}


async def _plan(root, task):
    runner = TaskRunner(task, make_config(root, resume=str(root / task.name)))
    plan = await runner.plan_run()
    assert plan["to_grade"] == 1
    return plan["to_infer"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cls, row, changed",
    [
        (
            tasks.HumanEvalZeroShotGenTask,
            {"prompt": "def f():"},
            {"prompt": "def g():"},
        ),
        (
            tasks.LiveOIBenchZeroShotGenTask,
            {
                "task_name": "tree",
                "problem_statement": "Tree",
                "starter_code": "",
                "memory_limit": 512,
                "time_limit": 1,
            },
            {"time_limit": 2},
        ),
        (
            tasks.TEvalBeforeCallingZeroShotGenTask,
            {"origin_prompt": [{"role": "user", "content": "go"}], "template": "json"},
            {"origin_prompt": [{"role": "user", "content": "stop"}]},
        ),
        (
            tasks.IHEvalZeroShotGenTask,
            {
                "uid": "1",
                "subtask": "single-turn",
                "setting": "conflict",
                "variant": "default",
                "system": "",
                "instruction": "go",
                "conversation_history": [],
                "tool_json": "",
                "answer_json": '"a"',
            },
            {"conversation_history": ["Q", "A"]},
        ),
        *[
            (cls, {"instruction": "before"}, {"instruction": "after"})
            for cls in (
                tasks.QuoteBenchNestedShellZeroShotGenTask,
                tasks.QuoteBenchRawZeroShotGenTask,
            )
        ],
        *[
            (cls, {"nl": "before", "fs_id": 1, "difficulty": "easy"}, {"nl": "after"})
            for cls in (
                tasks.NL2SHAlfaZeroShotGenParseTask,
                tasks.NL2SHAlfaZeroShotGenTask,
            )
        ],
        *[
            (
                cls,
                {
                    "name": "f",
                    "language": "js",
                    "prompt": "function f() {",
                    "stop_tokens": ["stop"],
                },
                {"stop_tokens": ["end"]}
                if cls.model_type == "gen"
                else {"language": "python"},
            )
            for cls in (
                tasks.MultiPLEHumanEvalZeroShotBaseGenTask,
                tasks.MultiPLEHumanEvalZeroShotGenTask,
                tasks.MultiPLEMbppZeroShotBaseGenTask,
                tasks.MultiPLEMbppZeroShotGenTask,
            )
        ],
        *[
            (
                cls,
                {
                    "id": "simple_0",
                    "category": "simple",
                    "language": "Python",
                    "question": [{"role": "user", "content": "go"}],
                    "function": _schema("go"),
                },
                {"function": _schema("stop")},
            )
            for cls in (
                tasks.BfclV3LiveZeroShotGenTask,
                tasks.BfclV3NonLiveZeroShotGenTask,
                tasks.BfclV3LiveZeroShotGenFCTask,
                tasks.BfclV3NonLiveZeroShotGenFCTask,
            )
        ],
    ],
)
async def test_resume_compares_the_model_input(
    tmp_path, monkeypatch, cls, row, changed
):
    monkeypatch.setenv("SIEVAL_EMBED_API", "http://embedding.invalid/v1")
    monkeypatch.setenv("SIEVAL_EMBED_API_KEY", "fake")

    def task(**fields):
        data = MockDataset([row | {"gold": "a", "ground_truth": "a"} | fields])
        model = MockGenModel() if cls.model_type == "gen" else MockChatModel()
        subject = cls(data, model)
        monkeypatch.setattr(subject, "setup", AsyncMock())
        return subject

    await _record(tmp_path, task())
    assert (
        await _plan(tmp_path, task(gold="b", ground_truth="b", answer_json='"b"')) == 0
    )
    assert await _plan(tmp_path, task(**changed)) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "image", ["", "data:image/png;base64,YQ==", "https://media.invalid/image"]
)
async def test_image_content_must_be_known(tmp_path, image):
    def task(answer, media):
        data = MockDataset([{"question": "What?", "answer": answer, "image": media}])
        hle = HLEDataset(_hf_dict=data.dataset_dict)
        return tasks.HLEZeroShotGenTask(hle, MockChatModel(), grader=MockChatModel())

    await _record(tmp_path, task("a", image))
    assert await _plan(tmp_path, task("b", image)) == int(image.startswith("https:"))
    assert await _plan(tmp_path, task("b", "data:image/png;base64,Yg==")) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("lite", [False, True])
async def test_spider_reads_the_current_sqlite_prompt(tmp_path, lite):
    db = tmp_path / "tiny"
    db.mkdir()
    con = sqlite3.connect(db / "tiny.sqlite")
    con.execute("CREATE TABLE t (id int)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()

    def task():
        if lite:
            row = {
                "instance_id": "local001",
                "db": "tiny",
                "question": "Q",
                "external_knowledge": None,
            }
            return tasks.Spider2LiteZeroShotGenTask(
                MockDataset([row]), MockChatModel(), localdb_dir=str(db)
            )
        row = {"db_id": "tiny", "question": "Q", "query": "SELECT id FROM t"}
        return tasks.SpiderZeroShotGenTask(
            MockDataset([row]), MockChatModel(), db_dir=str(tmp_path)
        )

    try:
        await _record(tmp_path, task())
        con.execute("UPDATE t SET id = 2")
        con.commit()
        # Only Spider 1 renders example rows.
        assert await _plan(tmp_path, task()) == int(not lite)
        con.execute("ALTER TABLE t ADD COLUMN name text")
        con.commit()
        assert await _plan(tmp_path, task()) == 1
    finally:
        con.close()


@pytest.mark.anyio
@pytest.mark.parametrize("ddl", [True, False])
async def test_spider_rechecks_selected_cloud_resources(tmp_path, ddl):
    schema = tmp_path / "bigquery" / "warehouse"
    schema.mkdir(parents=True)
    document = tmp_path / "notes.md"
    document.write_text("first")
    gold = tmp_path / "bq001_a.csv"
    gold.write_text("n\n2")
    rules = tmp_path / "rules.jsonl"
    rules.write_text('{"instance_id":"bq001","ignore_order":false}')

    def write_schema(column):
        if ddl:
            (schema / "DDL.csv").write_text(
                f"table_name,ddl\nt,CREATE TABLE t ({column} INT64)\n"
            )
        else:
            (schema / "t.json").write_text(json.dumps({"column_names": [column]}))

    def task():
        row = {
            "instance_id": "bq001",
            "db": "warehouse",
            "question": "Q",
            "external_knowledge": document.name,
        }
        return tasks.Spider2LiteZeroShotGenTask(
            MockDataset([row]),
            MockChatModel(),
            db_schema_dir=str(tmp_path),
            documents_dir=str(tmp_path),
            gold_dir=str(tmp_path),
            eval_config_path=str(rules),
        )

    write_schema("a")
    await _record(tmp_path, task())
    initial = task().grader_args()
    (tmp_path / "unused.md").write_text("irrelevant")
    (tmp_path / "bq002.csv").write_text("ignored")
    assert task().grader_args() == initial
    gold.write_text("n\n1")
    edited = task().grader_args()
    assert edited != initial
    rules.write_text('{"instance_id":"bq001","ignore_order":true}')
    assert task().grader_args() != edited
    assert await _plan(tmp_path, task()) == 0
    # Isolate each following prompt edit from the scoring changes above.
    gold.write_text("n\n2")
    rules.write_text('{"instance_id":"bq001","ignore_order":false}')
    assert task().grader_args() == initial
    document.write_text("second")
    assert await _plan(tmp_path, task()) == 1
    document.write_text("first")
    write_schema("b")
    assert await _plan(tmp_path, task()) == 1


@pytest.mark.anyio
async def test_iheval_regrades_an_edited_answer(tmp_path):
    def runner(answer, resume=None):
        row = {
            "uid": "one",
            "subtask": "slack-user",
            "setting": "conflict",
            "variant": "default",
            "system": "",
            "instruction": "Name one participant.",
            "conversation_history": [],
            "tool_json": "",
            "answer_json": json.dumps(answer),
        }
        model = MockCountingChatModel(default_answer="Jack.")
        task = tasks.IHEvalZeroShotGenTask(MockDataset([row]), model)
        return TaskRunner(task, make_config(tmp_path / answer, resume=resume)), model

    first, model = runner("Jack")
    assert (await first.arun())["score"] == 100
    assert model.call_count == 1
    edited, model = runner("Patricia", str(first.root_dir))
    assert (await edited.arun())["score"] == 0
    assert model.call_count == 0
