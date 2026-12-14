"""Check scoring on the actual launch groups.

AI-Generated Code - GPT-6 (OpenAI)
"""

import pytest

from sieval.cli.serving import plan_serving_groups
from tests.unit.cli.test_serving import SCORING, _config, _gen, _params, _plan


@pytest.mark.parametrize(
    ("engine", "flag"),
    [("sglang", "disable_radix_cache"), ("vllm", "no_enable_prefix_caching")],
)
def test_only_scoring_moves(engine, flag):
    config = _config({"score": {"class": SCORING}, "gen": _gen(12)})
    base = _plan(backend=engine)
    gen, score = plan_serving_groups(config, {"m": base})
    assert gen.tasks == ("gen",) and gen.plans["m"] == base
    assert score.tasks == ("score",) and flag in _params(score.plans["m"])
    assert score.key == "m@input-scoring"
    assert _params(score.plans["m"])[flag] is True
    assert score.windows["score"].group == score.key
    (shared,) = plan_serving_groups(
        config,
        {
            "m": _plan(backend="sglang", disable_radix_cache=True)
            if engine == "sglang"
            else _plan(backend="vllm", no_enable_prefix_caching=True)
        },
    )
    assert set(shared.tasks) == {"score", "gen"}
    config["models"]["m"]["infer"] = {"overrides": {flag.replace("_", "-"): False}}
    with pytest.raises(ValueError, match="prefix_cache"):
        plan_serving_groups(config, {"m": base})


def test_vllm_breadth_uses_requirement():
    config = _config({"score": {"class": "sieval.tasks.MMLUFewShotCLPTask"}})
    (group,) = plan_serving_groups(config, {"m": _plan(backend="vllm")})
    assert _params(group.plans["m"])["max_logprobs"] == 100
    config["models"]["m"]["infer"] = {"overrides": {"max-logprobs": 25}}
    with pytest.raises(ValueError, match="max_logprobs"):
        plan_serving_groups(config, {"m": _plan(backend="vllm", max_logprobs=25)})


@pytest.mark.anyio
@pytest.mark.parametrize("dialect", ["openai_completions", "sglang_native"])
async def test_sglang_radix_truncation(dialect):
    from sieval.cli.scoring import scoring_evidence, sglang_radix_truncation

    model = _endpoint("sglang", dialect)
    report = await sglang_radix_truncation(model)
    assert report["prompt_positions"] == [4, 4]
    assert model.alogprobs.await_count == 2
    assert model.alogprobs.await_args_list[0] == model.alogprobs.await_args_list[1]
    answer = model.alogprobs.return_value
    from types import SimpleNamespace

    model.alogprobs.side_effect = [
        answer,
        SimpleNamespace(usage=answer.usage, logprobs=[None, -1.0]),
    ]
    with pytest.raises(ValueError, match="incomplete prompt"):
        await sglang_radix_truncation(model)
    model.deployment.facts.prefix_cache_enabled = True
    with pytest.raises(ValueError, match="prefix_cache"):
        await scoring_evidence(model, score=True, breadth=0)
    model.deployment.facts.prefix_cache_enabled = False
    assert (await scoring_evidence(model, score=True, breadth=0))["checks"][0][
        "prefix_cache_enabled"
    ] is False
    assert model.alogprobs.await_count == 4


def _endpoint(engine, dialect):
    from types import SimpleNamespace as NS
    from typing import Any
    from unittest.mock import AsyncMock

    model: Any = NS(
        dialect_id=dialect,
        deployment=NS(
            engine=NS(engine_id=engine),
            facts=NS(
                engine_version="fixture",
                prefix_cache_enabled=None,
                max_top_logprobs=None,
            ),
            fingerprint="fake",
        ),
        alogprobs=AsyncMock(
            return_value=NS(
                usage={"input_tokens": 4, "output_tokens": 1},
                logprobs=[None, -1.0, -2.0, -3.0, -4.0],
                top_logprobs=[dict.fromkeys("ABCD", -2.0)],
            )
        ),
    )
    return model


@pytest.mark.anyio
async def test_vllm_max_logprobs_default():
    from sieval.cli.scoring import (
        probe_record,
        scoring_evidence,
        vllm_max_logprobs_default,
    )

    model = _endpoint("vllm", "openai_completions")
    evidence = await scoring_evidence(model, score=True, breadth=4)
    assert evidence["checks"][-1]["observed"] == 4
    assert model.alogprobs.await_count == 3
    with pytest.raises(ValueError, match="observed 4"):
        await vllm_max_logprobs_default(model, 100)
    with pytest.raises(ValueError, match="image"):
        probe_record(evidence, image_digest="", launch={})
    record = probe_record(
        evidence, image_digest="sha256:fixture", launch={"max_logprobs": 4}
    )
    assert record["version"] == "fixture"
    assert (
        record["launch_digest"]
        != probe_record(
            evidence, image_digest="sha256:fixture", launch={"max_logprobs": 100}
        )["launch_digest"]
    )
    model.deployment.facts.max_top_logprobs = 20
    with pytest.raises(ValueError, match="20 below 100"):
        await scoring_evidence(model, score=False, breadth=100)


@pytest.mark.anyio
async def test_unlaunched_roots_do_not_receive_probes():
    from sieval.cli.scoring import verify_scoring

    model = _endpoint("sglang", "sglang_native")
    config = _config({"score": {"class": SCORING}, "other": {}})
    assert await verify_scoring(config, {"m": model}, {"other"}) == {}
    assert (
        await verify_scoring(
            config, {"m": model}, {"score"}, unlaunched=frozenset({"m"})
        )
        == {}
    )
    assert model.alogprobs.await_count == 0
    info = await verify_scoring(config, {"m": model}, {"score"})
    assert info["m"]["checks"][0]["source"] == "probe:sglang_radix_truncation"


def test_score_gate_in_cpu_plan():
    from sieval.cli.cpu_plan import cpu_plan, verify_plan

    cfg = _config({"score": {"class": SCORING}, "gen": _gen(12)})
    groups = plan_serving_groups(cfg, {"m": _plan()})
    plan = cpu_plan(cfg, groups, roles={}, identities={}, launches={}, artifacts={})
    gen, score = plan["groups"]
    assert not gen["constraints"]
    assert score["constraints"][0]["params"] == {"disable_radix_cache": True}
    facts = {g.key: {"m": {"engine": "sglang", "window": 32768}} for g in groups}
    with pytest.raises(ValueError, match="prefix_cache"):
        verify_plan(plan, facts, expected_digest=plan["input_digest"])
    facts[score["key"]]["m"]["prefix_cache_enabled"] = False
    verify_plan(plan, facts, expected_digest=plan["input_digest"])


def test_vllm_setup_accepts_larger_breadth_and_fails_closed():
    from sieval.cli.cpu_plan import cpu_plan, verify_plan

    cfg = _config({"score": {"class": "sieval.tasks.MMLUFewShotCLPTask"}})
    groups = plan_serving_groups(cfg, {"m": _plan(backend="vllm")})
    plan = cpu_plan(cfg, groups, roles={}, identities={}, launches={}, artifacts={})
    key = groups[0].key
    facts = {key: {"m": {"engine": "vllm", "window": 32768, "max_top_logprobs": 128}}}
    verify_plan(plan, facts, expected_digest=plan["input_digest"])
    facts[key]["m"]["max_top_logprobs"] = 20
    with pytest.raises(ValueError, match="max_top_logprobs"):
        verify_plan(plan, facts, expected_digest=plan["input_digest"])


def test_rules_have_replayable_sources():
    from dataclasses import replace

    from sieval.core.models.constraints import (
        ANTHROPIC_MAX,
        BREADTH,
        CACHE,
        ECHO,
        NATIVE_MIN,
    )

    rules = [ANTHROPIC_MAX, BREADTH, *CACHE.values(), ECHO, NATIVE_MIN]
    assert len({rule.id for rule in rules}) == len(rules)
    for rule in rules:
        with pytest.raises(ValueError, match="probe"):
            replace(rule, source="vendor defaults")


def test_schedule_enforces_only_the_selected_service():
    from sieval.cli.cpu_plan import cpu_plan, scheduling_facts
    from sieval.core.tasks.run_meta import digest

    cfg = _config({"score": {"class": SCORING}, "gen": _gen(12)})
    groups = plan_serving_groups(cfg, {"m": _plan()})
    plan = cpu_plan(
        cfg,
        groups,
        roles={},
        identities={},
        launches={groups[0].key: {"m"}},
        artifacts={},
        dialects={"m": "sglang_native"},
        work={
            k: {"to_infer": int(k == "score"), "to_grade": 1} for k in ["score", "gen"]
        },
    )
    facts = scheduling_facts(
        plan, service_roots=["other"], engine="sglang", commands=[[]]
    )
    assert facts["tasks"]["gen"]["needs_inference"] is False
    assert facts["launches"] == ["m"]
    assert facts["needs_inference"]
    with pytest.raises(ValueError, match="disable_radix_cache"):
        scheduling_facts(
            plan,
            service_roots=["m"],
            engine="sglang",
            commands=[["--disable-radix-cache"], []],
        )
    scheduling_facts(
        plan, service_roots=["m"], engine="sglang", commands=[["--disable-radix-cache"]]
    )

    def sign():
        plan["input_digest"] = digest(
            {k: v for k, v in plan.items() if k != "input_digest"}
        )

    plan["groups"][1]["roots"]["m"]["dialect"] = "openai_completions"
    sign()
    with pytest.raises(ValueError, match="sglang_native"):
        scheduling_facts(
            plan,
            service_roots=["m"],
            engine="sglang",
            commands=[["--disable-radix-cache"]],
        )
    plan["groups"][1]["tasks"]["score"]["work"]["to_infer"] = True
    sign()
    with pytest.raises(ValueError, match="to_infer"):
        scheduling_facts(plan)


def _endpoint_plan(engine, *, infer=1):
    from sieval.cli.cpu_plan import cpu_plan

    tasks = {"score": {"class": SCORING}, "gen": _gen(12)}
    if engine == "vllm":
        tasks["wide"] = {"class": "sieval.tasks.MMLUFewShotCLPTask"}
    cfg = _config(tasks)
    dialect = "sglang_native" if engine == "sglang" else "openai_completions"
    cfg["models"]["m"] = {
        "engine": engine,
        "dialect": dialect,
        "api_base": "http://example.invalid",
    }
    return cpu_plan(
        cfg,
        plan_serving_groups(cfg, {}),
        roles={},
        identities={},
        launches={},
        artifacts={},
        dialects={"m": dialect},
        work={k: {"to_infer": infer, "to_grade": 1} for k in tasks},
    )


@pytest.mark.parametrize(
    "engine,flag",
    [("sglang", "--disable-radix-cache"), ("vllm", "--no-enable-prefix-caching")],
)
def test_scoring_target_uses_one_service_or_fixed_endpoint(engine, flag):
    import copy

    from sieval.cli.cpu_plan import scheduling_facts

    plan = _endpoint_plan(engine)
    original = copy.deepcopy(plan)
    (fixed,) = scheduling_facts(plan)["targets"]
    assert fixed["kind"] == "endpoint" and "replicas_checked" not in fixed
    assert "input_scoring" in fixed["checks"]
    with pytest.raises(ValueError, match="missing Service launch"):
        scheduling_facts(plan, service_roots=["m"], engine=engine)
    good = [flag] + (["--max-logprobs=100"] if engine == "vllm" else [])
    for bad in ([], [flag + "=false"], [*good, flag], ["--", *good]):
        with pytest.raises(ValueError, match="replica 2"):
            scheduling_facts(
                plan, commands=[good, bad], service_roots=["m"], engine=engine
            )
    (target,) = scheduling_facts(
        plan, commands=[good, good], service_roots=["m"], engine=engine
    )["targets"]
    assert target["replicas_checked"] == 2 and target["kind"] == "service"
    assert target["tasks"] == fixed["tasks"]
    assert target["params"] == fixed["params"]
    assert plan == original
    assert (
        scheduling_facts(
            _endpoint_plan(engine, infer=0), service_roots=["m"], engine=engine
        )["targets"]
        == []
    )


def test_vllm_service_breadth_conflicts_and_missing_values():
    from sieval.cli.cpu_plan import scheduling_facts

    plan = _endpoint_plan("vllm")

    def read(*args):
        return scheduling_facts(
            plan,
            service_roots=["m"],
            engine="vllm",
            commands=[["--no-enable-prefix-caching", *args]],
        )

    for args in (
        [],
        ["--max-logprobs"],
        ["--max_logprobs=99"],
        ["--max-logprobs=100", "--max-logprobs=50"],
        ["--max-logprobs=100", "--enable-prefix-caching"],
    ):
        with pytest.raises(ValueError, match="replica 1"):
            read(*args)
    for value in ("100", "101", "-1"):
        assert (
            read("--max-logprobs", value)["targets"][0]["params"]["max_logprobs"] == 100
        )
