"""Per-sample replay against a real prepared request and persisted records.

AI-Generated Code - GPT-6 (OpenAI)
"""

import json
from contextlib import suppress

import pytest

from sieval.core.runners import TaskRunner
from sieval.core.tasks.consts import TaskStage
from sieval.core.tasks.loader import TaskLoader
from tests.conftest import MockCountingChatModel, MockDataset, make_config
from tests.unit.core.runners.test_stage_resume import ANSWERS, SAMPLES, QATask


class Direct(QATask):
    replay_infer = True
    postprocess_from_inference = True

    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"], n=self._n)


class Extract(Direct):
    postprocess_from_inference = False

    async def postprocess(self, inf, ctx):
        result = await super().postprocess(inf, ctx)
        result["rollouts"][0]["prediction"] = ctx.raw_sample["answer"]
        return result


def make_runner(tmp_path, rows, *, cls=Direct, name="result", **options):
    model = MockCountingChatModel(answers=ANSWERS)
    task = cls(dataset=MockDataset(rows), model=model, name="qa")
    config = make_config(tmp_path, result_dir=str(tmp_path / name), **options)
    return TaskRunner(task, config), task, model


async def load(task, root, each=True):
    loader = TaskLoader(task=task, root_dir=root)
    records = await loader.load_initial_state()
    await loader.hydrate(
        records, set(), include_stages=set(TaskStage), record_each_stage=each
    )
    return records


@pytest.mark.anyio
@pytest.mark.parametrize("cls", [Direct, Extract])
@pytest.mark.parametrize("each", [True, False])
async def test_answer_edit_reuses_request_but_refreshes_reference(tmp_path, cls, each):
    first, _, _ = make_runner(tmp_path, SAMPLES, cls=cls, record_each_stage=each)
    await first.arun()
    rows = [dict(SAMPLES[0], answer="9"), *SAMPLES[1:]]
    cfg = {"cls": cls, "record_each_stage": each, "resume": str(first.root_dir)}
    plan, _, candidate = make_runner(tmp_path, rows, name="plan", **cfg)
    work = await plan.plan_run()
    assert (work["to_infer"], work["to_grade"], candidate.call_count) == (0, 1, 0)
    runner, task, model = make_runner(tmp_path, rows, name="second", **cfg)
    await runner.arun()
    assert model.call_count == 0
    assert task.calls["feedback"] == 1
    assert task.calls["postprocess"] == int(cls is Extract)
    records = await load(task, runner.root_dir, each)
    assert records[0].preprocess_result["reference"] == "9"
    assert records[0].feedback_result["rollouts"][0]["correct"] is (cls is Extract)
    assert records[0].infer_result.texts == ["2"]
    assert (await load(task, first.root_dir, each))[0].preprocess_result[
        "reference"
    ] == "2"
    again, task, model = make_runner(
        tmp_path,
        rows,
        name="third",
        cls=cls,
        record_each_stage=each,
        resume=str(runner.root_dir),
    )
    await again.arun()
    assert model.call_count == task.calls["feedback"] == 0
    assert (await load(task, again.root_dir, each))[0].preprocess_result[
        "reference"
    ] == "9"


@pytest.mark.anyio
async def test_prompt_edit_and_answer_edit_in_same_batch(tmp_path):
    first, _, _ = make_runner(tmp_path, SAMPLES)
    await first.arun()
    rows = [
        dict(SAMPLES[0], question="What is 3+4?"),
        dict(SAMPLES[1], answer="7"),
        SAMPLES[2],
    ]
    runner, task, model = make_runner(tmp_path, rows, resume=True)
    await runner.arun()
    assert model.call_count == 1
    counts = json.loads((runner.root_dir / "meta.json").read_text())["runs"][-1][
        "resume"
    ]
    assert (counts["restarted"], counts["regraded"], counts["kept"]) == (1, 1, 1)
    records = await load(task, runner.root_dir)
    assert records[0].infer_result.texts == ["unknown"]
    assert records[1].preprocess_result["reference"] == "7"


class Dialogue(Direct):
    replay_infer = True

    async def infer(self, pre, ctx):
        first = await self.model.agenerate(pre["prompt"])
        second = await self.model.agenerate(first.texts[0] + ctx.raw_sample["suffix"])
        return [first, second]

    async def postprocess(self, inf, ctx):
        return await super().postprocess(inf[-1], ctx)


@pytest.mark.anyio
async def test_second_request_changes_replays_only_first(tmp_path):
    first, _, model = make_runner(
        tmp_path, [dict(SAMPLES[0], suffix="a")], cls=Dialogue
    )
    await first.arun()
    assert model.call_count == 2
    runner, task, model = make_runner(
        tmp_path, [dict(SAMPLES[0], suffix="b")], cls=Dialogue, resume=True
    )
    await runner.arun()
    assert model.call_count == 1
    rec = (await load(task, runner.root_dir))[0]
    assert rec.infer_result[0].texts == ["2"]
    assert rec.stage == TaskStage.FINAL


class Judged(Direct):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._judge = MockCountingChatModel(default_answer="yes")

    async def feedback(self, post, ctx):
        from sieval.core.tasks.records import (
            GRADER_OUTPUT_KEY,
            build_judgement_record,
            build_rollout_judgement,
        )
        from sieval.core.utils.serialization import obj_to_dict

        vote = await self._judge.agenerate("Grade " + ctx.raw_sample["answer"])
        right = (
            vote.model["provenance"].dialect_id == "openai_chat"
            and vote.model["provenance"].model_identity.requested_model_id
            == "mock-chat"
            and vote.texts == ["yes"]
            and ctx.raw_sample.get("enabled", True)
        )
        detail = {GRADER_OUTPUT_KEY: obj_to_dict(vote, False)}
        return True, build_judgement_record(
            ctx.raw_sample["answer"], [build_rollout_judgement(0, right, extra=detail)]
        )


@pytest.mark.anyio
async def test_regrade_uses_matching_judge_request_only(tmp_path):
    first, task, _ = make_runner(tmp_path, SAMPLES, cls=Judged)
    await first.arun()
    assert task._judge.call_count == 3
    rows = [dict(SAMPLES[0], enabled=False), dict(SAMPLES[1], answer="7"), SAMPLES[2]]
    runner, task, model = make_runner(tmp_path, rows, resume=True, cls=Judged)
    await runner.arun()
    assert model.call_count == 0
    assert task._judge.call_count == 1
    records = await load(task, runner.root_dir)
    assert not records[0].feedback_result["n_correct"]
    assert records[1].feedback_result["reference"] == "7"


class Iterating(Direct):
    replay_infer = True

    async def infer(self, pre, ctx):
        text = pre["prompt"][0]["content"]
        if ctx.iteration:
            text += str(ctx.feedback_result["reference"])
        return await self.model.agenerate(text)

    async def feedback(self, post, ctx):
        _, vote = await super().feedback(post, ctx)
        return ctx.iteration == 1, vote


@pytest.mark.anyio
async def test_changed_feedback_replays_matching_first_turn_only(tmp_path):
    first, _, model = make_runner(
        tmp_path, SAMPLES[:1], cls=Iterating, max_iterations=2
    )
    await first.arun()
    assert model.call_count == 2
    runner, task, model = make_runner(
        tmp_path,
        [dict(SAMPLES[0], answer="7")],
        cls=Iterating,
        max_iterations=2,
        resume=True,
    )
    await runner.arun()
    assert model.call_count == 1
    result = (await load(task, runner.root_dir))[0]
    assert result.stage == TaskStage.FINAL
    assert result.iteration == 1
    assert result.feedback_result["reference"] == "7"


@pytest.mark.anyio
async def test_repeat_slot_is_part_of_request_reuse(tmp_path):
    first, _, _ = make_runner(tmp_path, [dict(SAMPLES[0], repeat_index=0)])
    await first.arun()
    runner, _, model = make_runner(
        tmp_path, [dict(SAMPLES[0], repeat_index=1)], resume=True
    )
    await runner.arun()
    assert model.call_count == 1


class Reworded(Direct):
    replay_infer = True

    async def preprocess(self, raw, ctx):
        return await super().preprocess(dict(raw), ctx)


class Forwarded(Direct):
    replay_infer = True

    async def infer(self, pre, ctx):
        return await self.model.agenerate(pre["prompt"][0]["content"] + "?", n=self._n)


@pytest.mark.anyio
@pytest.mark.parametrize(("cls", "calls"), [(Reworded, 0), (Forwarded, 1)])
async def test_check_sent_input_after_code_change(tmp_path, cls, calls):
    first, _, _ = make_runner(tmp_path, SAMPLES[:1])
    await first.arun()
    runner, _, model = make_runner(tmp_path, SAMPLES[:1], cls=cls, resume=True)
    await runner.arun()
    assert model.call_count == calls


@pytest.mark.anyio
async def test_no_replay_without_evidence(tmp_path):
    first, _, _ = make_runner(tmp_path, SAMPLES[:1], record_meta=False)
    await first.arun()
    runner, _, model = make_runner(
        tmp_path, [dict(SAMPLES[0], answer="7")], record_meta=False, resume=True
    )
    await runner.arun()
    assert model.call_count == 1


class WithFallback(Direct):
    replay_infer = True

    async def infer(self, pre, ctx):
        try:
            return await self.model.agenerate(pre["prompt"])
        except Exception:
            return await self.model.agenerate(SAMPLES[0]["question"])


@pytest.mark.anyio
async def test_infer_catching_a_miss_cannot_replay_a_fallback(tmp_path):
    first, _, _ = make_runner(tmp_path, SAMPLES[:1], cls=WithFallback)
    await first.arun()
    runner, task, model = make_runner(
        tmp_path, SAMPLES[1:2], cls=WithFallback, resume=True
    )
    await runner.arun()
    assert model.call_count == 1
    assert (await load(task, runner.root_dir))[0].infer_result.texts == ["5"]


class Transformed(Direct):
    replay_infer = True

    async def infer(self, pre, ctx):
        result = await self.model.agenerate(pre["prompt"])
        result.texts[0] += "!"
        return result


@pytest.mark.anyio
async def test_in_place_transformation_is_not_a_recorded_response(tmp_path):
    first, _, _ = make_runner(tmp_path, SAMPLES[:1], cls=Transformed)
    await first.arun()
    runner, task, model = make_runner(
        tmp_path, [dict(SAMPLES[0], answer="7")], cls=Transformed, resume=True
    )
    await runner.arun()
    assert (await load(task, runner.root_dir))[0].infer_result.texts == ["2!"]
    assert model.call_count == 1


class CallsWhileRendering(Direct):
    async def preprocess(self, raw, ctx):
        with suppress(Exception):
            await self.model.agenerate("Classify " + raw["question"])
        return await super().preprocess(raw, ctx)


@pytest.mark.anyio
async def test_older_prompt_comparison_never_sends_from_plan(tmp_path):
    from tests.unit.core.runners.test_stage_resume import _strip_identities

    first, _, _ = make_runner(tmp_path, SAMPLES[:1])
    await first.arun()
    _strip_identities(first.root_dir)
    model = MockCountingChatModel(answers=ANSWERS)
    task = CallsWhileRendering(dataset=MockDataset(SAMPLES[:1]), model=model, name="qa")
    plan = TaskRunner(
        task,
        make_config(
            tmp_path, result_dir=str(tmp_path / "plan"), resume=str(first.root_dir)
        ),
        legacy_match={"data": True, "inference": True},
    )
    work = await plan.plan_run()
    assert (model.call_count, work["to_infer"]) == (0, 1)


class Derived(Direct):
    replay_infer = True
    postprocess_from_inference = False

    async def infer(self, pre, ctx):
        from sieval.core.tasks import TaskStageOutput

        answer = await self.model.agenerate(pre["prompt"])
        return TaskStageOutput(value=ctx.raw_sample["answer"], responses=[answer])

    async def postprocess(self, inf, ctx):
        return await super().postprocess(inf.responses[0], ctx)


@pytest.mark.anyio
@pytest.mark.parametrize("each", [True, False])
async def test_replay_rebuilds_derived_value_and_keeps_raw_evidence(tmp_path, each):
    for i, ref in enumerate(["2", "3", "3", "4"]):
        runner, task, model = make_runner(
            tmp_path,
            [dict(SAMPLES[0], answer=ref)],
            cls=Derived,
            name=str(i),
            resume=str(tmp_path / str(i - 1)) if i else None,
            record_each_stage=each,
        )
        await runner.arun()
        assert model.call_count == int(not i)
        record = (await load(task, runner.root_dir, each))[0]
        assert record.infer_result.value == ref
        assert record.infer_result.responses[0].texts == ["2"]
        assert record.feedback_result["rollouts"][0]["correct"] == (i == 0)
