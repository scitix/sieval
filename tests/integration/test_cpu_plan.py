"""The CPU contract uses identities from the real dry run.

AI-Generated Code - GPT-6 (OpenAI)
"""

import json
from typing import Any, cast

import pytest

from sieval.cli.cpu_plan import verify_plan
from sieval.cli.run import _run_dry_run
from tests.integration.test_output_budget import _policy
from tests.integration.test_output_budget import wire as wire


@pytest.mark.anyio
async def test_frozen_endpoint_plan(tmp_path):
    source = _policy(tmp_path)
    report = await _run_dry_run(source)
    assert report["n_errors"] == 0, report.get("checks")
    plan = cast(dict[str, Any], report["plan"])
    assert plan == (await _run_dry_run(source))["plan"]
    assert "api_key" not in json.dumps(plan)
    assert plan["stage_identities"]["t"]["inference"].startswith("sha256:")
    group = plan["groups"][0]
    assert group["tasks"]["t"]["root"] == "candidate"
    assert group["tasks"]["t"]["budget"]["max_total_tokens"] == 3300
    with pytest.raises(ValueError, match="missing"):
        verify_plan(plan, {}, expected_digest=plan["input_digest"])
    facts = {
        group["key"]: {
            "candidate": {
                "window": 4096,
                "engine": "sglang",
                "dialect": "openai_chat",
                "counts_prompt": True,
            }
        }
    }
    verify_plan(plan, facts, expected_digest=plan["input_digest"])
    facts[group["key"]]["candidate"]["window"] = 2048
    with pytest.raises(ValueError, match="window"):
        verify_plan(plan, facts, expected_digest=plan["input_digest"])
    with pytest.raises(ValueError, match="digest"):
        verify_plan(plan, facts, expected_digest="stale")
    with pytest.raises(ValueError, match="version"):
        verify_plan(
            dict(plan, plan_version=99), facts, expected_digest=plan["input_digest"]
        )
    source.write_text(source.read_text().replace("3300", "3500"))
    changed = cast(dict[str, Any], (await _run_dry_run(source))["plan"])
    assert changed["input_digest"] != plan["input_digest"]
    assert (
        changed["stage_identities"]["t"]["inference"]
        != plan["stage_identities"]["t"]["inference"]
    )


@pytest.mark.anyio
async def test_plan_rejects_tampering_and_matches_execution(tmp_path, wire):  # noqa: F811
    from sieval.cli.session import arun_session
    from tests.integration.test_output_budget import _Engine

    source = _policy(tmp_path)
    engine = _Engine()
    wire.before = engine
    plan = cast(dict[str, Any], (await _run_dry_run(source))["plan"])
    assert not engine.sent and not engine.counted
    with pytest.raises(ValueError, match="digest"):
        verify_plan(
            dict(plan, pending_checks=[]), {}, expected_digest=plan["input_digest"]
        )
    assert not (tmp_path / "results").exists()
    await arun_session(source)
    actual = json.loads((tmp_path / "results" / "t" / "meta.json").read_text())
    assert (
        plan["stage_identities"]["t"]["inference"]
        == actual["identity"]["inference"]["digest"]
    )
