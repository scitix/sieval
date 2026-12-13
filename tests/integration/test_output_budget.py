"""
Pattern: a task's output budget is sized against the window its model serves.

A YAML run over real clients and an in-process wire. The task declares a
ceiling through ``output_budget_for``; the endpoint states ``engine: sglang``
and its ``context_limit``. Each request asks for up to the ceiling, as much as
the window leaves after the prompt (counted by the engine's ``/tokenize``) and
the reserve; a prompt that leaves no room is a ``context_overflow`` decided by
arithmetic and never sent; a request the window cut is counted under
``budget_clamped`` and, where it stopped at the cut budget, flagged; and a
refusal of a prompt that fit fails the sample as ``budget_overflow``.

AI-Generated Code - Claude Opus 5.5 (Anthropic)
"""

import json
from pathlib import Path

import httpx
import pytest

from sieval.cli.serving import (
    ServingShortfallError,
    check_context_fits,
    task_budgets,
)
from sieval.cli.session import arun_session
from sieval.core.models.budget import OutputBudget
from sieval.core.models.requirements import TaskRequirements
from sieval.core.tasks.loader import TaskLoader
from tests.integration.test_api_key_env import CANDIDATE_HOST, _Wire
from tests.integration.test_api_key_env import wire as wire  # noqa: F401 -- fixture
from tests.integration.test_context_overflow import AnswerTask, _bare_task

#: The window the endpoint serves, and the task's ceiling and reserve.
WINDOW = 4096
CEILING = 2048
RESERVE = 16

#: What the engine's /tokenize counts for each question.
PROMPT_TOKENS = {"Q1": 100, "Q2": 5000, "Q3": 3000}

SAMPLES = [
    {"question": "Q1", "answer": "A1"},
    {"question": "Q2", "answer": "A2"},
    {"question": "Q3", "answer": "A3"},
]

#: SGLang's refusal when the prompt fit and the completion did not.
BUDGET_REFUSAL = (
    "Requested token count exceeds the model's maximum context length of 4096 "
    "tokens. You requested a total of 4148 tokens: 100 tokens from the input "
    "messages and 4048 tokens for the completion."
)


class BudgetTask(AnswerTask):
    """Sends its ceiling on every request, and declares it."""

    @classmethod
    def output_budget_for(cls, context):
        return OutputBudget(max_tokens=CEILING, reserve=RESERVE)

    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre, max_tokens=CEILING)


class AssumedWindowTask(BudgetTask):
    """Sizes against a window of its own, larger than the one served."""

    @classmethod
    def output_budget_for(cls, context):
        return OutputBudget(max_tokens=CEILING, reserve=RESERVE, window=40960)


class MalformedBudgetTask(BudgetTask):
    """Declares its budget in the wrong shape."""

    @classmethod
    def output_budget_for(cls, context):
        return {"max_tokens": CEILING}


class FloorTask(BudgetTask):
    """Needs a window far above its ceiling, as a long-context task would."""

    requires = TaskRequirements(min_context=8192)


class _Engine:
    """The candidate's ``/tokenize`` and chat routes."""

    def __init__(self, *, tokenize: bool = True, refuse: str | None = None) -> None:
        self.tokenize = tokenize
        self.refuse = refuse
        self.counted: list[dict] = []
        self.sent: dict[str, int | None] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response | None:
        if request.url.host != CANDIDATE_HOST:
            return None
        body = json.loads(request.content)
        question = body["messages"][-1]["content"]
        if request.url.path == "/tokenize":
            if not self.tokenize:
                return httpx.Response(404, json={"detail": "Not Found"})
            self.counted.append(body)
            return httpx.Response(
                200,
                json={
                    "tokens": [],
                    "count": PROMPT_TOKENS[question],
                    "max_model_len": WINDOW,
                },
            )
        assert request.url.path == "/v1/chat/completions"
        self.sent[question] = body.get("max_tokens")
        if question == self.refuse:
            return httpx.Response(400, json={"error": {"message": BUDGET_REFUSAL}})
        finish = "length" if question == "Q3" else "stop"
        return _chat(question.replace("Q", "A"), finish)


def _chat(text: str, finish: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "org/candidate",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _config(
    tmp_path: Path, task_class: str = "BudgetTask", *, engine: str | None = "sglang"
) -> Path:
    config = tmp_path / "eval.yaml"
    engine_line = f"engine: {engine}" if engine else ""
    config.write_text(
        f"""\
result_dir: "{tmp_path / "results"}"
models:
  candidate:
    name: org/candidate
    api_base: https://{CANDIDATE_HOST}/v1
    api_key: k
    {engine_line}
    context_limit: {WINDOW}
    args:
      max_retries: 0
      stream: false
datasets:
  ds:
    class: tests.conftest.MockDataset
    args:
      samples: {json.dumps(SAMPLES)}
tasks:
  t:
    class: tests.integration.test_output_budget.{task_class}
    dataset: ds
    model: candidate
    runner_config:
      show_progress: false
""",
        encoding="utf-8",
    )
    return config


def _read(task_dir: Path, name: str) -> dict:
    return json.loads((task_dir / name).read_text())


async def _contexts(task_dir: Path) -> dict:
    loader = TaskLoader(task=_bare_task(), root_dir=task_dir)
    contexts = await loader.load_initial_state()
    await loader.hydrate(
        contexts, set(), include_stages={ctx.stage for ctx in contexts.values()}
    )
    return contexts


class TestSized:
    @pytest.mark.anyio
    async def test_each_request_asks_for_what_the_window_leaves(
        self,
        tmp_path: Path,
        wire: _Wire,  # noqa: F811
    ) -> None:
        engine = _Engine()
        wire.before = engine
        await arun_session(_config(tmp_path))
        task_dir = tmp_path / "results" / "t"

        # Q1 fits under its ceiling; Q3's prompt leaves less than the ceiling;
        # Q2's prompt is longer than the window, so it is never sent.
        assert engine.sent == {"Q1": CEILING, "Q3": WINDOW - 3000 - RESERVE}
        # The engine counted the chat prompt as the request renders it.
        assert all(body["model"] == "org/candidate" for body in engine.counted)
        assert {body["messages"][-1]["content"] for body in engine.counted} == {
            "Q1",
            "Q2",
            "Q3",
        }

        counts = _read(task_dir, "report.json")["sieval"]
        assert counts["failed"] == 0
        assert counts["context_overflow"] == 1
        assert counts["budget_clamped"] == 1
        anomalies = _read(task_dir, "anomalies.json")["samples"]
        assert anomalies["1"] == {"0": {"context_overflow": [0]}}
        assert anomalies["2"]["0"]["budget_truncated"] == [0]

        contexts = await _contexts(task_dir)
        q3 = contexts[2].infer_result
        assert q3.budget == {
            "max_tokens": CEILING,
            "sent": WINDOW - 3000 - RESERVE,
            "prompt_tokens": 3000,
            "window": WINDOW,
            "reserve": RESERVE,
        }
        assert contexts[0].infer_result.budget["sent"] == CEILING
        overflowed = contexts[1].stage_meta["inferred"][-1]["context_overflow"]
        assert "leaves no room" in overflowed[0]

    @pytest.mark.anyio
    async def test_a_refusal_of_a_prompt_that_fit_fails_the_sample(
        self,
        tmp_path: Path,
        wire: _Wire,  # noqa: F811
    ) -> None:
        engine = _Engine(refuse="Q1")
        wire.before = engine
        await arun_session(_config(tmp_path))
        task_dir = tmp_path / "results" / "t"

        counts = _read(task_dir, "report.json")["sieval"]
        assert counts["failed"] == 1
        # Not the model's limit, so not scored as a blank answer.
        assert counts["context_overflow"] == 1
        contexts = await _contexts(task_dir)
        assert contexts[0].error_reason == "budget_overflow"

    @pytest.mark.anyio
    async def test_without_a_count_the_wording_decides(
        self,
        tmp_path: Path,
        wire: _Wire,  # noqa: F811
    ) -> None:
        engine = _Engine(tokenize=False, refuse="Q1")
        wire.before = engine
        await arun_session(_config(tmp_path))
        task_dir = tmp_path / "results" / "t"

        # No count, so nothing was sized: each request carries its ceiling.
        assert set(engine.sent.values()) == {CEILING}
        contexts = await _contexts(task_dir)
        assert contexts[0].error_reason == "budget_overflow"
        assert contexts[2].infer_result.budget is None


class TestFitCheck:
    def _config(self, tmp_path: Path, task_class: str, engine: str | None) -> dict:
        import yaml

        return yaml.safe_load(_config(tmp_path, task_class, engine=engine).read_text())

    def test_a_ceiling_the_window_cannot_hold_runs_on_a_counting_engine(
        self, tmp_path: Path
    ) -> None:
        config = self._config(tmp_path, "BudgetTask", "sglang")
        config["models"]["candidate"]["context_limit"] = CEILING
        assert check_context_fits(config, None) == []

    def test_an_endpoint_that_cannot_count_is_refused_it(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, "BudgetTask", None)
        config["models"]["candidate"]["context_limit"] = CEILING
        with pytest.raises(ServingShortfallError, match="counts a prompt"):
            check_context_fits(config, None)

    def test_a_task_sizing_against_a_larger_window_is_refused(
        self, tmp_path: Path
    ) -> None:
        config = self._config(tmp_path, "AssumedWindowTask", "sglang")
        with pytest.raises(
            ServingShortfallError, match=r"window of 40960; model 'candidate'.* 4096"
        ):
            check_context_fits(config, None)

    def test_the_dry_run_reports_the_largest_budget(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, "BudgetTask", "sglang")
        assert task_budgets(config, {"t": 2000}) == {
            "t": {
                "max_tokens": CEILING,
                "reserve": RESERVE,
                "window": 2000,
                "largest": 2000 - 1 - RESERVE,
            }
        }

    def test_a_hook_returning_another_shape_is_refused(self, tmp_path: Path) -> None:
        config = self._config(tmp_path, "MalformedBudgetTask", "sglang")
        with pytest.raises(TypeError, match="must return an OutputBudget or None"):
            check_context_fits(config, None)

    def test_a_budget_never_lowers_the_tasks_min_context(self, tmp_path: Path) -> None:
        """A sizing budget does not make a long-context task fit a small window."""
        config = self._config(tmp_path, "FloorTask", "sglang")
        with pytest.raises(
            ServingShortfallError, match=r"needs 8192 tokens \(its min_context\)"
        ):
            check_context_fits(config, None)


class PolicyTask(AnswerTask):
    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre)


def _policy(tmp_path: Path, spec: str = "max_new_tokens: 2048, max_total_tokens: 3300"):
    config = _config(tmp_path, "PolicyTask")
    config.write_text(
        config.read_text().replace(
            "    dataset: ds", "    dataset: ds\n    token_budget: {" + spec + "}"
        )
    )
    return config


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("max_new_tokens: 2048, max_total_tokens: 3300", {"Q1": 2048, "Q3": 300}),
        ("max_total_tokens: 3300", {"Q1": 3200, "Q3": 300}),
        ("max_new_tokens: 2048", {"Q1": 2048, "Q3": 1096}),
    ],
)
async def test_policy_sizes_candidate(tmp_path, wire, spec, expected):  # noqa: F811
    engine = _Engine()
    wire.before = engine
    await arun_session(_policy(tmp_path, spec))
    assert engine.sent == expected


@pytest.mark.anyio
async def test_total_requires_engine_count(tmp_path, wire):  # noqa: F811
    engine = _Engine(tokenize=False)
    wire.before = engine
    await arun_session(_policy(tmp_path))
    assert engine.sent == {}
    assert engine.counted == []
    assert all(
        c.error_reason == "budget_overflow"
        for c in (await _contexts(tmp_path / "results" / "t")).values()
    )


@pytest.mark.parametrize(
    "override",
    ["max_tokens", "max_completion_tokens", "max_new_tokens", "max_output_tokens"],
)
@pytest.mark.parametrize("source", ["task", "root"])
def test_exact_limits_never_mix_with_policy(tmp_path, override, source):
    import yaml

    from sieval.cli.resolution import config_output_budgets

    data = yaml.safe_load(_policy(tmp_path).read_text())
    if source == "task":
        data["tasks"]["t"]["infer_args"] = {override: 4096}
    else:
        data["models"]["candidate"]["args"][override] = 4096
    with pytest.raises(ValueError, match="conflicts with raw"):
        config_output_budgets(data)


def test_reasoning_normalizes_without_spending_tokens():
    from sieval.cli.resolution import candidate_arguments

    args = candidate_arguments({"reasoning": {"effort": "high"}}, {})
    assert args == {"reasoning_effort": "high"}
    with pytest.raises(ValueError, match="only once"):
        candidate_arguments({"reasoning": {"budget_tokens": 1024}}, args)
    with pytest.raises(ValueError, match="mutually exclusive"):
        candidate_arguments(
            {"reasoning": {"effort": "high", "budget_tokens": 1024}}, {}
        )
    assert candidate_arguments({"reasoning": {"budget_tokens": 1024}}, {}) == {
        "reasoning": {"budget_tokens": 1024}
    }


@pytest.mark.anyio
async def test_plugin_ceiling_without_declared_window_remains_exact(tmp_path, wire):  # noqa: F811
    engine = _Engine()
    wire.before = engine
    path = _config(tmp_path, engine=None)
    path.write_text(path.read_text().replace(f"    context_limit: {WINDOW}\n", ""))
    await arun_session(path)
    assert engine.sent == dict.fromkeys(PROMPT_TOKENS, CEILING)
    assert not engine.counted


@pytest.mark.anyio
async def test_admission_sees_the_rendered_count_and_final_ceiling(
    tmp_path: Path, wire: _Wire, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: F811
    from sieval.core.models.admission import KVAdmissionBudget
    from sieval.core.models.deployment import ConnectionPool

    class Spy(KVAdmissionBudget):
        def weight(self, n, max_tokens, *, prompt_tokens=None):
            seen.append((n, prompt_tokens, max_tokens))
            return super().weight(n, max_tokens, prompt_tokens=prompt_tokens)

    seen = []
    budget = Spy(10000, context=WINDOW)

    async def admission(_pool):
        return budget

    monkeypatch.setattr(ConnectionPool, "admission", admission)
    wire.before = _Engine()
    await arun_session(_config(tmp_path))
    assert sorted(seen) == [(1, 100, 2048), (1, 3000, 1080)]
