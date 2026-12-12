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
