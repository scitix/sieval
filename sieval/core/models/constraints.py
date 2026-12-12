"""Closed scoring constraints shared by planning, readiness and request lowering.

AI-Generated Code - GPT-6 (OpenAI)
"""

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Constraint:
    id: str
    source: str
    scope: str
    impact: Literal["silent", "error"]
    remedy: str

    def __post_init__(self) -> None:
        if not re.fullmatch(
            r"probe:[a-z][a-z0-9_]+|spec:https://[^ ]+/[a-f0-9]{40}/[^ ]+#[^ ]+",
            self.source,
        ):
            raise ValueError("expected a named probe or pinned specification")


@dataclass(frozen=True)
class Conflict(Constraint):
    disable: str


@dataclass(frozen=True)
class Ceiling(Constraint):
    option: str


@dataclass(frozen=True)
class Floor(Constraint):
    minimum: int


@dataclass(frozen=True)
class Mandatory(Constraint):
    field: str


@dataclass(frozen=True)
class Pinned(Constraint):
    field: str
    value: bool


CACHE = {
    "sglang": Conflict(
        "sglang.input_scoring.prefix_cache",
        "probe:sglang_radix_truncation",
        "sglang",
        "silent",
        "disable radix caching on the scoring engine",
        "disable_radix_cache",
    ),
    "vllm": Conflict(
        "vllm.input_scoring.prefix_cache",
        "probe:vllm_echo_prefix_cache",
        "vllm",
        "error",
        "disable prefix caching on the scoring engine",
        "no_enable_prefix_caching",
    ),
}
BREADTH = Ceiling(
    "vllm.scoring.max_logprobs",
    "probe:vllm_max_logprobs_default",
    "vllm",
    "silent",
    "raise the logprob limit to the declared breadth",
    "max_logprobs",
)
# These contracts pin the existing wire adapters. They do not assert vendor
# defaults or apply native sampling semantics to a different frontend.
_SPEC = (
    "spec:https://github.com/scitix/sieval/blob/06583fadd459bbbbada4eea27eb422ab253b1432"
    + "/sieval/core/models/dialects/"
)
NATIVE_MIN = Floor(
    "sglang_native.scoring.minimum",
    _SPEC + "sglang_native.py#L553",
    "sglang_native",
    "error",
    "decode one token when scoring",
    1,
)
ANTHROPIC_MAX = Mandatory(
    "anthropic_messages.required.max_tokens",
    _SPEC + "anthropic_messages.py#L1919",
    "anthropic_messages",
    "error",
    "declare the output limit",
    "sampling.max_tokens",
)
ECHO = Pinned(
    "openai_completions.input_scoring.echo",
    _SPEC + "openai_completions.py#L476",
    "openai_completions",
    "silent",
    "include input positions",
    "echo",
    True,
)
