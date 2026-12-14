"""Exercise the release probe without a GPU.

AI-Generated Code - GPT-6 (OpenAI)
"""

import pytest

from scripts.probe_scoring import positions, validate


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "values", [[None, -1.0], [None, None, -1.0], [None, -0.5, -1.0]]
)
def test_warm_cache_must_preserve_every_scored_position(native, values):
    response = {
        "usage": {"prompt_tokens": 3},
        "choices": [{"logprobs": {"token_logprobs": values}}],
        "meta_info": {
            "prompt_tokens": 3,
            "input_token_logprobs": [[v] for v in values],
        },
    }
    actual = positions(response, native)
    assert actual["observed"] == len(values)
    assert actual["complete"] is (values == [None, -0.5, -1.0])


def test_reject_a_short_second_span_and_insufficient_logprob_breadth():
    ok = {"complete": True, "expected": 10}
    for bad in [{"status": 400}, {"expected": 5, "complete": True}]:
        with pytest.raises(ValueError, match="coverage"):
            validate("sglang", {"native": [ok, bad]})
    for breadth in [{"width": 20}, {"status": 400}]:
        with pytest.raises(ValueError, match="breadth"):
            validate("vllm", {"echo": [ok, ok], "breadth": breadth})
    validate("vllm", {"echo": [ok, ok], "breadth": {"width": 100}})
