"""Compare the request after defaults, budget sizing and dialect lowering.

A trace belongs to a single stage of one sample. Only digests go into stage
metadata. Answers stay in the task's normal output records. A probe may only
read a matching prefix and never reaches admission or the network.

AI-Generated Code - GPT-6 (OpenAI)
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sieval.core.utils.serialization import obj_to_dict

from ._fingerprint import fingerprint_mapping
from ._legacy_bridge import ModelOutput
from .dialect import PreparedRequest
from .ir import ChatInput, ImagePart, Request

if TYPE_CHECKING:
    from .model import Model


class ReplayMiss(Exception):
    """The recorded response cannot answer this request offline."""


def request_fingerprint(
    model: "Model", projected: Request, prepared: PreparedRequest
) -> str | None:
    # Remote media and provider session state can change behind the same ID.
    if projected.session.previous_response_id or projected.session.opaque_continuation:
        return None
    if isinstance(projected.input, ChatInput) and any(
        isinstance(part, ImagePart) and part.url
        for message in projected.input.messages
        for part in message.content
    ):
        return None
    try:
        body = prepared.thaw_body()
        body.pop("model", None)  # model identity is checked separately
        return fingerprint_mapping(
            {
                "dialect": model.dialect_id,
                "operation": prepared.operation,
                "body": body,
                "input": obj_to_dict(projected, False, preserve_none=True),
            }
        )
    except (ValueError, TypeError):
        return None


def response_fingerprint(output: object) -> str | None:
    """Snapshot the raw response before a task can mutate it in place."""
    try:
        return fingerprint_mapping(obj_to_dict(output, False))
    except (ValueError, TypeError):
        return None


@dataclass
class CallTrace:
    """Each slot is consumed once, in call order. A miss ends replay."""

    roles: dict[int, str]
    previous: list[tuple[str, ModelOutput]] = field(default_factory=list)
    offline: bool = False
    legacy_chat: dict[str, object] | None = None
    keys: list[str | None] = field(default_factory=list)
    outputs: list[str | None] = field(default_factory=list)
    missed: bool = False
    reused: int = 0
    pending: dict[int, int] = field(default_factory=dict)

    def key(
        self, model: "Model", projected: Request, prepared: PreparedRequest
    ) -> str | None:
        role = self.roles.get(id(model))
        if not role:
            return None
        key = request_fingerprint(model, projected, prepared)
        if key is None:
            return None
        return fingerprint_mapping({"role": role, "request": key})

    def record(
        self, model: "Model", projected: Request, prepared: PreparedRequest
    ) -> int:
        if self.offline:
            self.missed = True
            raise ReplayMiss
        self.keys.append(self.key(model, projected, prepared))
        self.outputs.append(None)
        return len(self.keys) - 1

    def answer(
        self, model: "Model", projected: Request, prepared: PreparedRequest
    ) -> ModelOutput | None:
        pos = len(self.keys)
        if not self.missed and pos == self.reused and pos < len(self.previous):
            key, output = self.previous[pos]
            current = self.key(model, projected, prepared)
            if self.legacy_chat is not None:
                # OpenAI chat historically kept messages on the prompt and
                # every other request field except model on the output.
                body = prepared.thaw_body()
                body.pop("model", None)
                if (
                    model.dialect_id != "openai_chat"
                    or prepared.operation != "chat.completions.create"
                    or fingerprint_mapping(body)
                    != fingerprint_mapping(self.legacy_chat)
                ):
                    raise ReplayMiss
            if current is not None and (current == key or self.legacy_chat is not None):
                self.keys.append(current)
                self.outputs.append(response_fingerprint(output))
                self.reused += 1
                return output
        if self.offline:
            raise ReplayMiss
        return None

    def stamps(self, outputs: list[object]) -> dict[str, str | None]:
        """Exclude partial, retried or reordered calls and transformed answers."""
        if self.missed or len(self.keys) != len(outputs):
            return {}
        stamps: dict[str, str | None] = {}
        for i, stored in enumerate(outputs):
            key, original = self.keys[i], self.outputs[i]
            if not key or not original or original != response_fingerprint(stored):
                return {}
            stamps[f"request.{i}"] = key
            stamps[f"response.{i}"] = original
        return stamps


_SCOPE: ContextVar[CallTrace | None] = ContextVar("stage_calls", default=None)


def current_trace() -> CallTrace | None:
    return _SCOPE.get()


@contextmanager
def trace_calls(trace: CallTrace | None) -> Iterator[None]:
    token = _SCOPE.set(trace)
    try:
        yield
    finally:
        _SCOPE.reset(token)
