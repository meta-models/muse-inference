# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""HTTP -> production Glimmer app -> pinned worker protocol, without model weights."""

import os
import re
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from muse_inference import glimmer
from muse_inference.config import load_settings
from muse_inference.resources import resource_path

LEGACY = "tokenizers/glimmer_1_0"
CURRENT = "tokenizers/glimmer_1_5"
USER = {"role": "user", "content": "Hello"}


@pytest.fixture(scope="module")
def app_for(tmp_path_factory):
    source = Path(__file__).resolve().parents[1] / "python/src/muse_inference"
    if find_spec("muse_inference._vendor") is None:
        if (
            Path(glimmer.__file__).resolve().parent == source
            and "RELEASE_PLATFORM" not in os.environ
        ):
            pytest.skip(
                "Unstaged source checkout: run with the built wheel or stage the pinned serving runtime"
            )
        pytest.fail("The release package is missing muse_inference._vendor")

    root = tmp_path_factory.mktemp("glimmer-serving")
    with pytest.MonkeyPatch.context() as patch:
        # Substitute the executable, not the app factory, tokenizer, request
        # normalizer, session runtime, or multiplexed worker client. The worker
        # echoes its input as hex so response parsing cannot strip prompt markers.
        worker = root / "echo_worker"
        worker.write_text(
            f"#!{sys.executable}\n"
            + """
import json, sys
print(json.dumps({"ready": True, "multiplexed": True}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    assert request["op"] == "generate"
    rid = request["request_id"]
    print(json.dumps({"request_id": rid, "token": request["prompt"].encode().hex()}))
    print(json.dumps({"request_id": rid, "done": True, "finish_reason": "stop"}), flush=True)
"""
        )
        worker.chmod(0o700)
        patch.setattr(glimmer, "native_dir", lambda: root)
        patch.setenv("HF_HUB_OFFLINE", "1")
        model = root / "unused.pte"
        model.touch()
        model.with_name("aoti_cuda_blob.ptd").touch()  # Real CLI path validation on Linux.

        def build(tokenizer):
            settings = load_settings({"tokenizer": str(tokenizer), "worker": worker.name})
            return TestClient(
                glimmer.build_app(model, settings, api_dialect="openai", evict_idle_sessions=False)
            )

        yield build


@pytest.fixture(scope="module")
def current(app_for):
    with app_for(CURRENT) as client:
        yield client


def post(client, messages=None, **options):
    return client.post("/v1/chat/completions", json={"messages": messages or [USER], **options})


def worker_prompt(client, **options):
    response = post(client, **options)
    assert response.status_code == 200, response.text
    return bytes.fromhex(response.json()["choices"][0]["message"]["content"]).decode()


def strengths(prompt):
    return re.findall(r"^Reasoning strength: (\w+)\.$", prompt, re.MULTILINE)


def test_bundled_1_0_preserves_serving_template_and_efforts(app_for):
    with app_for(LEGACY) as client:
        # The vendored 1.0 template renders a leading developer message as the
        # first system block. The HF 1.0 template does not, even with the same effort.
        prompt = worker_prompt(
            client, messages=[{"role": "developer", "content": "Be brief."}, USER]
        )
        assert prompt.startswith("<|start|>system<|message|>Be brief.\n")
        assert strengths(prompt) == ["high"]
        assert strengths(worker_prompt(client, reasoning={"effort": "low"})) == ["low"]
        assert post(client, reasoning_effort="xhigh").status_code == 400


def test_bundled_1_5_default(current):
    assert strengths(worker_prompt(current)) == ["512"]


@pytest.mark.parametrize(
    "effort,expected", [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)]
)
@pytest.mark.parametrize("nested", [False, True], ids=["openai", "openrouter"])
def test_bundled_1_5_reasoning_controls(current, effort, expected, nested):
    options = {"reasoning": {"effort": effort}} if nested else {"reasoning_effort": effort}
    assert strengths(worker_prompt(current, **options)) == [str(expected)]


def test_agreeing_reasoning_controls(current):
    assert strengths(
        worker_prompt(current, reasoning_effort="medium", reasoning={"effort": "medium"})
    ) == ["32"]


@pytest.mark.parametrize(
    "other",
    [
        {"reasoning": {"effort": "medium"}},
        {"chat_template_kwargs": {"reasoning_effort": "medium"}},
        {"chat_template_kwargs": {"reasoning_strength": "medium"}},
    ],
)
def test_conflicting_reasoning_controls(current, other):
    response = post(current, reasoning_effort="low", **other)
    assert response.status_code == 400, response.text
    assert "conflict" in response.json()["error"]["message"].lower()


@pytest.mark.parametrize(
    "control",
    [
        {"response_format": {"type": "json_object"}},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "string"}},
            }
        },
        {"structured_outputs": {"json": {"type": "string"}}},
    ],
)
def test_structured_output_is_an_unsupported_http_guarantee(current, control):
    response = post(current, **control)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unsupported_parameter"
    assert next(iter(control)) in response.json()["error"]["message"]


def test_external_template_is_per_app(app_for, current, tmp_path):
    # Renamed from 1.5 to the legacy basename: neither name nor model ID may
    # select a bundled template in place of this external directory's own file.
    custom = shutil.copytree(resource_path(CURRENT), tmp_path / "glimmer_1_0")
    (custom / "chat_template.jinja").write_text(
        "{{ bos_token }}CUSTOM/{{ reasoning_effort | default('local-default') }}:"
        "{{ messages[-1].content }}<|start|>assistant"
    )
    with app_for(LEGACY) as legacy, app_for(custom) as external:
        assert worker_prompt(external) == "CUSTOM/local-default:Hello<|start|>assistant"
        assert strengths(worker_prompt(current, reasoning_effort="high")) == ["256"]
        assert strengths(worker_prompt(legacy, reasoning_effort="high")) == ["high"]
        assert (
            worker_prompt(external, reasoning={"effort": "high"})
            == "CUSTOM/high:Hello<|start|>assistant"
        )
    assert strengths(worker_prompt(current)) == ["512"]


def test_responses_text_and_function_history(current):
    body = {
        "model": "glimmer_1_5",
        "instructions": "Be brief.",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "function_call", "name": "weather", "call_id": "c1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "Sunny"},
        ],
        "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}],
        "reasoning": {"effort": "low"},
    }
    result = current.post("/v1/responses", json=body)
    assert result.status_code == 200, result.text
    response = result.json()
    assert response["status"] == "completed"
    prompt = bytes.fromhex(response["output"][0]["content"][0]["text"]).decode()
    assert all(s in prompt for s in ("Be brief.", "Weather?", "weather", "Sunny"))
    assert strengths(prompt) == ["8"]
    assert response["usage"]["total_tokens"] >= 0


def test_responses_stream(current):
    import json

    body = {"model": "glimmer_1_5", "input": "hello", "stream": True}
    result = current.post("/v1/responses", json=body)
    assert result.status_code == 200, result.text
    events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "response.created"
    assert events[0]["response"]["output"] == []
    assert events[-1]["type"] == "response.completed"
    text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert "hello" in bytes.fromhex(text).decode()
    assert events[-1]["response"]["output"][0]["content"][0]["text"] == text
    assert events[-1]["response"]["usage"] is not None


@pytest.mark.parametrize("options,status", [
    ({"model": "missing"}, 404),
    ({"store": True}, 400),
    ({"previous_response_id": "resp_1"}, 400),
    ({"input": [{"role": "user", "content": [{"type": "input_image"}]}]}, 400),
    ({"max_output_tokens": 0}, 400),
    ({"tools": [{"type": "web_search"}]}, 400),
])
def test_responses_errors(current, options, status):
    body = {"model": "glimmer_1_5", "input": "hi", **options}
    result = current.post("/v1/responses", json=body)
    assert result.status_code == status, result.text
    assert "error" in result.json()
