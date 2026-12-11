"""Additive response metadata must not invalidate otherwise usable replies.

AI-Generated Code - GPT-6 (OpenAI)
"""

import copy
import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from openai.types.responses import Response as SDKResponse

from sieval.core.models.dialect import OutputContractError, PreparedRequest
from sieval.core.models.ir import (
    CompletionInput,
    OpaqueContinuation,
    Request,
    Response,
    SchedulingParams,
    ScoringParams,
    SessionParams,
)
from tests.unit.core.models.dialects import (
    test_anthropic_messages as anthropic,
)
from tests.unit.core.models.dialects import (
    test_google_genai as genai,
)
from tests.unit.core.models.dialects import (
    test_google_interactions as interactions,
)
from tests.unit.core.models.dialects import (
    test_openai_chat as chat,
)
from tests.unit.core.models.dialects import (
    test_openai_completions as completions,
)
from tests.unit.core.models.dialects import (
    test_openai_responses as responses,
)
from tests.unit.core.models.dialects import (
    test_sglang_native as sglang,
)
from tests.unit.core.models.dialects import (
    test_vllm_native as vllm,
)

_PATHS: dict[str, tuple[tuple[str | int, ...], ...]] = {
    "openai_completions": ((), ("choices", 0), ("usage",)),
    "openai_chat": ((), ("choices", 0), ("choices", 0, "message"), ("usage",)),
    "openai_responses": (
        (),
        ("output", 1),
        ("output", 1, "content", 0),
        ("output", 0),
        ("usage",),
    ),
    "anthropic_messages": ((), ("content", 0), ("usage",)),
    "google_genai": (
        (),
        ("candidates", 0),
        ("candidates", 0, "content"),
        ("candidates", 0, "content", "parts", 0),
        ("usageMetadata",),
    ),
    "google_interactions": ((), ("steps", 0), ("steps", 0, "content", 0), ("usage",)),
    "sglang_native": ((), ("meta_info",), ("meta_info", "finish_reason")),
    "vllm_native": ((), ("choices", 0), ("usage",)),
}


def _payload(name: str) -> Any:
    return {
        "openai_completions": lambda: completions._response(
            completions._choice(text="ok"), usage=completions._usage(1, 1)
        ),
        "openai_chat": lambda: chat._response(usage=chat._usage(1, 1, 2)),
        "openai_responses": lambda: responses._response(
            responses._reasoning(),
            cast(SimpleNamespace, responses._message()),
            usage=responses._usage(),
        ),
        "anthropic_messages": anthropic._response,
        "google_genai": genai._response,
        "google_interactions": interactions._reply,
        "sglang_native": lambda: {"text": "ok", "meta_info": sglang._meta()},
        "vllm_native": vllm._reply,
    }[name]()


async def _run(name: str, payload: Any) -> Response:
    if name == "openai_completions":
        return await completions._dialect(payload)[0].arun(
            Request(input=CompletionInput("hello"))
        )
    if name == "openai_chat":
        return await chat._dialect(payload)[0].arun(Request(input=chat._chat()))
    if name == "openai_responses":
        return await responses._dialect(payload)[0].arun(
            Request(input=responses._chat())
        )
    if name == "anthropic_messages":
        return await anthropic._run(
            lambda req: httpx.Response(200, request=req, json=payload)
        )
    if name == "google_genai":
        return await genai._run(
            lambda req: httpx.Response(200, request=req, json=payload)
        )
    if name == "google_interactions":
        return await interactions._run(interactions._json_handler(payload))
    if name == "sglang_native":
        return (await sglang._run(payload, sglang._request()))[0]
    return (await vllm._run(payload, vllm._request()))[0]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name,path", [(name, path) for name, paths in _PATHS.items() for path in paths]
)
@pytest.mark.parametrize("extension", [None, {"trace": ["opaque", {"value": True}]}])
async def test_additive_response_fields_keep_the_known_result(
    name: str, path: tuple[str | int, ...], extension: Any
) -> None:
    baseline = _payload(name)
    expected = await _run(name, baseline)
    changed = copy.deepcopy(baseline)
    target = changed
    for key in path:
        if isinstance(target, (Mapping, list)):
            target = target[key]
        else:
            assert isinstance(key, str)
            target = getattr(target, key)
    if isinstance(target, dict):
        target["vendor_extension"] = extension
    else:
        target.vendor_extension = extension
    actual = await _run(name, changed)
    assert actual.texts == expected.texts
    assert actual.finish_reasons == expected.finish_reasons
    assert actual.usage == expected.usage


@pytest.mark.anyio
@pytest.mark.parametrize("sdk", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
async def test_responses_phase_selects_answer_and_replays_complete_history(
    sdk: bool, stream: bool, reasoning: bool
) -> None:
    payload = responses._sdk_response_payload()
    commentary = {
        "id": "msg_commentary",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "commentary",
        "content": [
            {"type": "output_text", "text": "Checking the answer. ", "annotations": []}
        ],
        "vendor_extension": {"audit": "preserve"},
        "future_flag": None,
    }
    final = {
        "id": "msg_final",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [
            {"type": "output_text", "text": '{"equivalent":true}', "annotations": []}
        ],
    }
    original_output = payload["output"]
    assert isinstance(original_output, list)
    payload["output"] = ([original_output[0]] if reasoning else []) + [
        commentary,
        final,
    ]
    raw: Any = SDKResponse.model_validate(payload) if sdk else payload
    if stream:

        async def events() -> Any:
            yield {"type": "response.completed", "response": raw}

        dialect, _ = responses._dialect(events())
    else:
        dialect, _ = responses._dialect(raw)
    result = await dialect.arun(
        Request(input=responses._chat(), scheduling=SchedulingParams(stream=stream))
    )
    assert result.texts == ('{"equivalent":true}',)
    assert result.reasoning is not None and result.reasoning[0] is not None
    opaque = result.reasoning[0].opaque_roundtrip
    assert opaque is not None
    saved = json.loads(opaque)["items"]
    assert saved[-2:] == [commentary, final]
    _, prepared = responses._prepare_for_audit(
        dialect,
        Request(
            input=responses._chat(),
            session=SessionParams(
                opaque_continuation=OpaqueContinuation("openai_responses", opaque)
            ),
        ),
    )
    assert isinstance(prepared, PreparedRequest)
    assert prepared.body["input"] == saved + [
        {"type": "message", "role": "user", "content": "hello"}
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("phase", [None, "commentary", "final_answer"])
async def test_documented_phases_are_valid_with_reasoning(phase: str | None) -> None:
    message = cast(SimpleNamespace, responses._message())
    message.phase = phase
    result = await _run(
        "openai_responses", responses._response(responses._reasoning(), message)
    )
    assert result.texts == (("" if phase == "commentary" else "ok"),)
    assert result.reasoning is not None and result.reasoning[0] is not None
    opaque = result.reasoning[0].opaque_roundtrip
    assert opaque is not None
    assert json.loads(opaque)["items"][-1]["phase"] == phase


@pytest.mark.anyio
@pytest.mark.parametrize("phase", [1, True, {}, "analysis"])
async def test_invalid_phase_is_not_silently_treated_as_final(phase: Any) -> None:
    message = cast(SimpleNamespace, responses._message())
    message.phase = phase
    with pytest.raises(OutputContractError, match="phase"):
        await _run("openai_responses", responses._response(message))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name,payload",
    [
        ("anthropic_messages", {**anthropic._response(), "future_semantic": {}}),
        (
            "anthropic_messages",
            {
                **anthropic._response(),
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "future": True},
            },
        ),
        (
            "anthropic_messages",
            anthropic._response([{"type": "text", "text": "x", "future": True}]),
        ),
        (
            "anthropic_messages",
            anthropic._response(
                [{"type": "thinking", "thinking": "x", "signature": "sig", "x": 1}]
            ),
        ),
        (
            "anthropic_messages",
            anthropic._response(
                [{"type": "redacted_thinking", "data": "x", "future": True}]
            ),
        ),
        (
            "anthropic_messages",
            anthropic._response(
                [
                    {
                        "type": "tool_use",
                        "id": "id",
                        "name": "x",
                        "input": {},
                        "future": True,
                    }
                ],
                stop_reason="tool_use",
            ),
        ),
        (
            "anthropic_messages",
            anthropic._response(
                usage={"input_tokens": 1, "output_tokens": 1, "future": 1}
            ),
        ),
        (
            "anthropic_messages",
            anthropic._response(
                usage={
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "output_tokens_details": {"thinking_tokens": 0, "future": 0},
                }
            ),
        ),
        ("google_genai", genai._response(parts=[{"text": "x", "future": True}])),
        ("google_genai", {"role": "model", "parts": [{"text": "x"}], "extra": 1}),
        (
            "google_genai",
            {"role": "model", "parts": [{"text": "t", "thought": True, "x": 1}]},
        ),
        (
            "google_interactions",
            {"steps": [{**interactions._model_output("x"), "id": "s"}]},
        ),
        (
            "google_interactions",
            {
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "x", "bogus": 1}],
                    }
                ]
            },
        ),
        ("google_interactions", {"steps": [{**interactions._thought(), "bogus": 1}]}),
        (
            "google_interactions",
            {
                "steps": [
                    {
                        "type": "thought",
                        "summary": [{"type": "text", "text": "x", "extra": 1}],
                    }
                ]
            },
        ),
    ],
)
async def test_native_metadata_is_accepted(name: str, payload: Any) -> None:
    if name == "google_genai" and "role" in payload:
        payload = genai._response(candidate_extra={"content": payload})
    elif name == "google_interactions":
        payload = interactions._reply(**payload)
    result = await _run(name, payload)
    assert result.finish_reasons is not None
    assert len(result.texts) == len(result.finish_reasons) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["anthropic_messages", "google_interactions"])
@pytest.mark.parametrize("position", [0, 2, 5, 6])
async def test_unknown_diagnostic_events_do_not_replace_stream_lifecycle(
    name: str, position: int
) -> None:
    if name == "anthropic_messages":
        anthropic_events: list[dict[str, object]] = [
            anthropic._stream_start(),
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok", "vendor_extension": None},
            },
            {"type": "content_block_stop", "index": 0},
            anthropic._stream_delta(),
            {"type": "message_stop"},
        ]
        anthropic_events.insert(
            position, {"type": "provider.diagnostic", "vendor_extension": {"trace": 1}}
        )
        anthropic_events[1]["vendor_extension"] = True
        result = await anthropic._run(
            lambda req: httpx.Response(
                200,
                request=req,
                content=anthropic._sse(*anthropic_events),
                headers={"content-type": "text/event-stream"},
            ),
            anthropic._request(scheduling=SchedulingParams(stream=True)),
        )
    else:
        interaction_events = [
            interactions._created(),
            interactions._start(0, {"type": "model_output"}),
            interactions._delta(
                0, {"type": "text", "text": "ok", "vendor_extension": None}
            ),
            interactions._stop(0),
            interactions._completed(),
            interactions._DONE,
        ]
        interaction_events.insert(
            position,
            {"event_type": "provider.diagnostic", "vendor_extension": {"trace": 1}},
        )
        result = await interactions._run(
            interactions._stream(interactions._sse(*interaction_events)),
            interactions._request(scheduling=SchedulingParams(stream=True)),
        )
    assert result.texts == ("ok",)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name", ["anthropic_messages", "google_genai", "google_interactions"]
)
async def test_native_continuation_retains_metadata_through_the_next_request(
    name: str,
) -> None:
    marker = {"trace": ["native-metadata", None]}
    if name == "anthropic_messages":
        payload = anthropic._response(
            [
                {
                    "type": "thinking",
                    "thinking": "check",
                    "signature": "sig",
                    "vendor_extension": marker,
                },
                {"type": "text", "text": "ok", "vendor_extension": marker},
            ]
        )
        module = anthropic
    elif name == "google_genai":
        payload = genai._response(
            parts=[
                {"text": "ok", "thoughtSignature": "sig", "vendor_extension": marker}
            ],
            candidate_extra={
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": "ok",
                            "thoughtSignature": "sig",
                            "vendor_extension": marker,
                        }
                    ],
                    "vendor_extension": marker,
                }
            },
        )
        module = genai
    else:
        payload = interactions._reply(
            steps=[
                {**interactions._thought(), "vendor_extension": marker},
                {**interactions._model_output("ok"), "vendor_extension": marker},
            ]
        )
        module = interactions
    first = await _run(name, payload)
    assert first.reasoning is not None and first.reasoning[0] is not None
    opaque = first.reasoning[0].opaque_roundtrip
    assert isinstance(opaque, str)
    assert "native-metadata" in opaque
    sent: list[Any] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(200, request=req, json=_payload(name))

    await module._run(
        handler,
        module._request(
            session=SessionParams(opaque_continuation=OpaqueContinuation(name, opaque))
        ),
    )
    assert len(sent) == 1
    assert json.dumps(sent[0]).count("native-metadata") == opaque.count(
        "native-metadata"
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"unknown": None},
        {"summary": [{"type": "summary_text", "text": "ok", "extra": None}]},
        {"content": [{"type": "reasoning_text", "text": "ok", "extra": None}]},
    ],
)
def test_responses_opaque_extensions_survive_preparation(extra: dict[str, Any]) -> None:
    opaque = responses._opaque_reasoning_continuation(**extra)
    dialect, _ = responses._dialect()
    _, prepared = responses._prepare_for_audit(
        dialect,
        Request(
            input=responses._chat(),
            session=SessionParams(
                opaque_continuation=OpaqueContinuation("openai_responses", opaque)
            ),
        ),
    )
    items = prepared.thaw_body()["input"]
    assert isinstance(items, list)
    assert items[0] == json.loads(opaque)["items"][0]


@pytest.mark.parametrize("phase", [None, "commentary", "final_answer"])
def test_phase_is_not_valid_on_user_history(phase: str | None) -> None:
    opaque = json.loads(responses._opaque_reasoning_continuation())
    opaque["items"].insert(
        0, {"type": "message", "role": "user", "content": "hello", "phase": phase}
    )
    dialect, _ = responses._dialect()
    with pytest.raises(responses.DialectError, match="only valid on assistant"):
        responses._prepare_for_audit(
            dialect,
            Request(
                input=responses._chat(),
                session=SessionParams(
                    opaque_continuation=OpaqueContinuation(
                        "openai_responses", json.dumps(opaque)
                    )
                ),
            ),
        )


@pytest.mark.anyio
async def test_commentary_does_not_contribute_answer_citations_or_logprobs() -> None:

    commentary = cast(
        SimpleNamespace,
        responses._message(
            responses._text(
                "Checking",
                annotations=[
                    SimpleNamespace(
                        type="url_citation",
                        url="https://commentary.example",
                        title="commentary",
                        start_index=0,
                        end_index=8,
                    )
                ],
            )
        ),
    )
    commentary.phase = "commentary"
    final = cast(
        SimpleNamespace,
        responses._message(
            responses._text(
                "A",
                logprobs=[responses._logprob()],
                annotations=[
                    SimpleNamespace(
                        type="url_citation",
                        url="https://answer.example",
                        title="answer",
                        start_index=0,
                        end_index=1,
                    )
                ],
            )
        ),
    )
    final.phase = "final_answer"
    dialect, _ = responses._dialect(responses._response(commentary, final))
    result = await dialect.arun(
        Request(
            input=responses._chat(),
            scoring=ScoringParams(sampled_logprobs=True, top_logprobs=1),
        )
    )
    assert result.texts == ("A",)
    assert result.logprobs is not None and len(result.logprobs) == 1
    assert result.citations is not None and [
        citation.url for citation in result.citations
    ] == ["https://answer.example"]
