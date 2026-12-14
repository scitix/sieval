"""Run paired scoring checks in a pinned, disposable GPU image.

AI-Generated Code - GPT-6 (OpenAI)
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib.metadata import version

PROMPT = "Compute the sum of the first ten positive integers. The result is " * 16
BASE = "http://127.0.0.1:18982"


def request(route, payload=None):
    req = urllib.request.Request(
        BASE + route,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def positions(reply, native):
    if native:
        meta = reply["meta_info"]
        length = meta["prompt_tokens"]
        values = [pair[0] for pair in meta["input_token_logprobs"]]
    else:
        length = reply["usage"]["prompt_tokens"]
        values = reply["choices"][0]["logprobs"]["token_logprobs"]
    return {
        "expected": length,
        "observed": len(values),
        "complete": length > 1
        and len(values) >= length
        and all(isinstance(x, (int, float)) for x in values[1:length]),
    }


def observe(route, payload, read):
    try:
        return read(request(route, payload))
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "detail": exc.read(512).decode(errors="replace")}


def measure(engine, model):
    native = engine == "sglang"
    payload = {"model": model, "prompt": PROMPT, "temperature": 0, "max_tokens": 1}
    checks = {}
    if native:
        data = {
            "text": PROMPT,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0},
            "return_logprob": True,
            "logprob_start_len": 0,
        }
        checks["native"] = [
            observe("/generate", data, lambda r: positions(r, True)) for _ in range(2)
        ]
    checks["echo"] = [
        observe(
            "/v1/completions",
            dict(payload, logprobs=1, echo=True),
            lambda r: positions(r, False),
        )
        for _ in range(2)
    ]
    if not native:
        checks["breadth"] = observe(
            "/v1/completions",
            dict(payload, logprobs=100, echo=False),
            lambda r: {"width": len(r["choices"][0]["logprobs"]["top_logprobs"][0])},
        )
    return checks


def validate(engine, checks):
    route = "native" if engine == "sglang" else "echo"
    pair = checks[route]
    if (
        len(pair) != 2
        or not all(r.get("complete") for r in pair)
        or pair[0]["expected"] != pair[1]["expected"]
    ):
        raise ValueError(f"{engine}: incomplete prompt coverage")
    if engine == "vllm" and checks["breadth"].get("width", 0) < 100:
        raise ValueError("vllm: insufficient logprob breadth")


def run(engine, model, image, tuned):
    command = [sys.executable, "-m"]
    if engine == "sglang":
        command += [
            "sglang.launch_server",
            "--model-path",
            model,
            "--mem-fraction-static",
            "0.75",
            "--disable-cuda-graph",
        ]
        if tuned:
            command += ["--disable-radix-cache"]
    else:
        command += [
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--gpu-memory-utilization",
            "0.75",
            "--max-model-len",
            "4096",
            "--enforce-eager",
        ]
        if tuned:
            command += ["--no-enable-prefix-caching", "--max-logprobs", "100"]
    command += ["--host", "127.0.0.1", "--port", "18982"]
    proc = subprocess.Popen(command, start_new_session=True)
    try:
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}")
            try:
                if request("/v1/models")["data"]:
                    break
            except OSError:
                pass
            time.sleep(3)
        else:
            raise TimeoutError("server readiness")
        checks = measure(engine, model)
        print(
            "SCORING",
            json.dumps(
                {
                    "engine": engine,
                    "version": version(engine),
                    "image": image,
                    "args": command[2:],
                    "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                    "tuned": tuned,
                    "checks": checks,
                }
            ),
            flush=True,
        )
        if tuned:
            validate(engine, checks)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["sglang", "vllm"])
    parser.add_argument("model")
    parser.add_argument("image")
    opts = parser.parse_args()
    if not re.fullmatch(r".+@sha256:[a-f0-9]{64}", opts.image):
        parser.error("provide the immutable image reference")
    for selected in (False, True):
        run(opts.engine, opts.model, opts.image, selected)
