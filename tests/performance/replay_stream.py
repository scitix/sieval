"""Offline buffered SSE replay. Run with python -m tests.performance.replay_stream.

AI-Generated Code - GPT-6 (OpenAI)
"""

import asyncio
import json
import sys
import time

import httpx
from openai import AsyncOpenAI

from sieval.core.models.dialects.openai_chat import OpenAIChatDialect
from sieval.core.models.ir import (
    ChatInput,
    ChatMessage,
    Request,
    SchedulingParams,
    TextPart,
)


async def replay(width: int, frames: int) -> None:
    chunk = b'data: {"id":"s","object":"chat.completion.chunk","model":"m","created":1,"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}\n\n'  # noqa: E501
    body = chunk * frames + chunk.replace(b"null", b'"stop"') + b"data: [DONE]\n\n"

    def reply(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    async with AsyncOpenAI(
        api_key="mock", base_url="https://mock.invalid/v1", http_client=client
    ) as sdk:
        dialect = OpenAIChatDialect(sdk, "m")
        req = Request(
            input=ChatInput((ChatMessage("user", (TextPart("hello"),)),)),
            scheduling=SchedulingParams(stream=True),
        )
        await dialect.arun(req)
        start = time.monotonic()
        jobs = asyncio.gather(*(dialect.arun(req) for _ in range(width)))
        lag = []
        while not jobs.done():
            before = time.monotonic()
            await asyncio.sleep(0.01)
            lag.append(max(0, time.monotonic() - before - 0.01))
        results = await jobs
        elapsed = time.monotonic() - start
        assert all(r.texts[0] == "x" * (frames + 1) for r in results)
        print(
            json.dumps(
                {
                    "width": width,
                    "frames": frames,
                    "seconds": elapsed,
                    "ticks": len(lag),
                    "max_lag": max(lag),
                }
            )
        )


if __name__ == "__main__":
    asyncio.run(replay(int(sys.argv[1]), int(sys.argv[2])))
