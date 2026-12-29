# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Ensure the live smoke script fails on broken responses instead of reporting success."""

import importlib.util
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "smoke_test", Path(__file__).resolve().parents[1] / "scripts/smoke_test.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_wheel_smoke_passes_snapshot_filename_to_server(tmp_path, monkeypatch):
    import muse_inference

    blob = tmp_path / "blobs" / "digest"
    blob.parent.mkdir()
    blob.write_bytes(b"test program")
    checkpoint = tmp_path / "snapshot" / "model.pte"
    checkpoint.parent.mkdir()
    checkpoint.symlink_to(blob)
    checkpoint.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))

    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    monkeypatch.setenv("no_proxy", "lower.example")
    monkeypatch.setenv("NO_PROXY", "upper.example")

    def inspect_launch(command, **kwargs):
        assert Path(command[command.index("--model") + 1]) == checkpoint
        env = kwargs["env"]
        assert env["http_proxy"] == "http://proxy.invalid:8080"
        assert env["NO_PROXY"] == env["no_proxy"]
        assert set(env["no_proxy"].split(",")) == {"lower.example", "upper.example", "127.0.0.1", "localhost", "::1"}
        raise RuntimeError("checked server command")

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["run"]
    with pytest.raises(RuntimeError, match="checked server command"):
        run(tmp_path / "reports", checkpoint, model_format=".pte")


def test_cuda_release_smoke_serves_a_solo_export_without_dflash(tmp_path, monkeypatch):
    """The CUDA release smoke serves a local solo .pte with --no-dflash; that export has no DFlash
    program, so the worker must not be asked for DFlash."""
    import platform
    from unittest.mock import Mock

    import muse_inference
    from muse_inference import glimmer, runtime
    from muse_inference.cli import main

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "solo.pte"
    model.write_bytes(b"test program")
    model.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))
    seen = []

    def inspect_launch(command, **kwargs):
        seen.append(command)
        raise RuntimeError("checked server command")

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["run"]
    with pytest.raises(RuntimeError, match="checked server command"):
        run(tmp_path / "reports", model, model_format=".pte", no_dflash=True)
    command = seen[0]
    assert "--no-dflash" in command
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(command[command.index("serve"):]) == 0
    settings = serve.call_args.args[1]
    assert settings.dflash is False
    options = glimmer.server_options(model, settings)
    assert options[options.index("--backend") + 1] == "cuda"
    assert "--dflash" not in options and "--dflash-n-draft" not in options


@pytest.mark.parametrize("device", [None, "gpu"])
def test_wheel_smoke_passes_the_native_device(tmp_path, monkeypatch, device):
    import muse_inference

    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))
    seen = []

    def inspect_launch(command, **kwargs):
        seen.append(command)
        raise RuntimeError("checked server command")

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["run"]
    with pytest.raises(RuntimeError, match="checked server command"):
        run(tmp_path / "reports", model, device, model_format=".ptn")
    command = seen[0]
    if device is None:
        assert "--native-device" not in command
    else:
        assert command[command.index("--native-device") + 1] == device


@pytest.mark.parametrize("tokenizer", [None, "tokenizers/glimmer_1_5"])
def test_wheel_smoke_passes_a_bundled_tokenizer(tmp_path, monkeypatch, tokenizer):
    import muse_inference

    model = tmp_path / "model.ptn"
    model.write_bytes(b"ptn")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))
    seen = []

    def inspect_launch(command, **kwargs):
        seen.append(command)
        raise RuntimeError("checked server command")

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["run"]
    with pytest.raises(RuntimeError, match="checked server command"):
        run(tmp_path / "reports", model, "gpu", tokenizer, model_format=".ptn")
    command = seen[0]
    if tokenizer is None:
        assert "--tokenizer" not in command
    else:
        assert command[command.index("--tokenizer") + 1] == tokenizer


@pytest.mark.parametrize("value", ["tokenizers/glimmer_1_5", "tokenizers/glimmer_1_0"])
def test_wheel_smoke_accepts_bundled_tokenizer_profiles(value):
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["bundled_tokenizer"]
    assert check(value) == value


@pytest.mark.parametrize("value", ["/abs/tokenizers/glimmer_1_5", "tokenizers/../tokenizers/glimmer_1_5",
                                   "tokenizers/missing", "glimmer_1_5", "tokenizers", ""])
def test_wheel_smoke_refuses_anything_but_a_bundled_tokenizer(value):
    import argparse

    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["bundled_tokenizer"]
    with pytest.raises(argparse.ArgumentTypeError, match="bundled tokenizer profile"):
        check(value)


@pytest.mark.parametrize(("scale", "flag"), [(1, False), (4, True)])
def test_wheel_smoke_forwards_the_token_budget_scale(tmp_path, scale, flag):
    command = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["smoke_command"](
        "http://127.0.0.1:1", tmp_path, scale)
    assert ("--token-budget-scale" in command) is flag
    if flag:
        assert command[command.index("--token-budget-scale") + 1] == "4"


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "x", ""])
def test_token_budget_scale_must_be_a_positive_integer(value):
    import argparse

    for check in (runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["positive_int"],
                  smoke.positive_int):
        with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
            check(value)
    with pytest.raises(SystemExit):
        smoke.main(["--token-budget-scale", value])


@pytest.mark.parametrize(("scale", "budgets"), [(1, [1, 128, 512]), (4, [1, 512, 2048])])
def test_turn_budgets_above_one_are_scaled(monkeypatch, scale, budgets):
    import contextlib
    import io
    import json as _json

    server = smoke.Server("http://localhost:8000", "fixture", 10, scale)
    sent = []

    @contextlib.contextmanager
    def request(method, path, body=None):
        sent.append(body["max_tokens"])
        reply = {"choices": [{"message": {"role": "assistant", "content": "OK"},
                              "finish_reason": "length" if body["max_tokens"] == 1 else "stop"}],
                 "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
                           "prompt_tokens_details": {"cached_tokens": 0}}}
        yield io.BytesIO(_json.dumps(reply).encode())

    monkeypatch.setattr(server, "request", request)
    server.chat("one", "s", [{"role": "user", "content": "x"}], max_tokens=1, expected_finish="length")
    server.chat("short", "s", [{"role": "user", "content": "x"}], max_tokens=128)
    server.chat("long", "s", [{"role": "user", "content": "x"}], max_tokens=512)
    assert sent == budgets


def test_the_smoke_command_line_reaches_the_server_and_the_smoke(tmp_path, monkeypatch):
    """--native-device and --token-budget-scale travel from smoke_wheel's command line to the
    server and to every smoke turn, the hops the ROCm GPU smoke relies on."""
    import contextlib
    import signal
    from types import SimpleNamespace

    import muse_inference

    model = tmp_path / "model.ptn"
    model.write_bytes(b"ptn")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))
    smoke_wheel = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))
    real_popen = subprocess.Popen
    servers, smokes = [], []

    def launch(command, **kwargs):
        servers.append(command)
        return real_popen(["sleep", "60"], start_new_session=True)

    def smoke_run(command, **kwargs):
        smokes.append(command)
        return subprocess.CompletedProcess(command, 0)

    class Opener:
        def open(self, url, timeout):
            return contextlib.nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", smoke_run)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setitem(smoke_wheel["run"].__globals__, "build_opener", lambda *args: Opener())
    smoke_wheel["main"](["--model", str(model), "--format", "ptn", "--native-device", "gpu",
                         "--token-budget-scale", "4", "--output", str(tmp_path / "reports")])
    assert servers[0][servers[0].index("--native-device") + 1] == "gpu"
    command = smokes[0]
    assert command[2].endswith("scripts/smoke_test.py")
    created = []

    class Recorded(smoke.Server):
        def __init__(self, *args):
            super().__init__(*args)
            created.append(self)
            raise KeyboardInterrupt

    monkeypatch.setattr(smoke, "Server", Recorded)
    with pytest.raises(KeyboardInterrupt):
        smoke.main(command[3:])
    server, sent = created[0], []

    @contextlib.contextmanager
    def request(method, path, body=None):
        sent.append(body["max_tokens"])
        yield io.BytesIO(json.dumps({"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
                                               "prompt_tokens_details": {"cached_tokens": 0}}}).encode())

    monkeypatch.setattr(server, "request", request)
    server.chat("turn", "s", [{"role": "user", "content": "x"}], max_tokens=512)
    assert sent == [2048]


def test_the_wheel_smoke_validates_the_scale_as_the_smoke_does():
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["positive_int"]
    assert check.__code__.co_filename.endswith("scripts/smoke_test.py")


def test_wheel_smoke_requires_explicit_model():
    script = Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert proc.returncode == 2 and "required: --model" in proc.stderr


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_local_smoke_model_preflight(platform, tmp_path, monkeypatch):
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["check_model"]
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(ValueError, match="absolute"):
        check(Path("model.pte"), ".pte")
    with pytest.raises(ValueError, match="non-empty"):
        check(tmp_path / "missing.pte", ".pte")
    with pytest.raises(ValueError, match="found 0"):
        check(tmp_path, ".pte")
    model = tmp_path / "example model.pte"
    model.write_bytes(b"test program")
    if platform == "linux":
        with pytest.raises(ValueError, match="aoti_cuda_blob.ptd"):
            check(tmp_path, ".pte")
        model.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    assert check(tmp_path, ".pte") == check(model, ".pte") == model
    (tmp_path / "second.pte").touch()
    with pytest.raises(ValueError, match="found 2"):
        check(tmp_path, ".pte")


def test_each_wheel_checks_the_model_format_it_serves(tmp_path, monkeypatch):
    # The ROCm wheel serves a .ptn and the CUDA wheel a .pte with its data file, even side by side.
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["check_model"]
    monkeypatch.setattr(sys, "platform", "linux")
    pte, ptn = tmp_path / "model.pte", tmp_path / "model.ptn"
    for path in (pte, ptn, tmp_path / "aoti_cuda_blob.ptd", tmp_path / "dflash.ptn"):
        path.write_bytes(b"export")
    assert check(tmp_path, ".pte") == check(pte, ".pte") == pte
    assert check(tmp_path, ".ptn") == check(ptn, ".ptn") == ptn
    with pytest.raises(ValueError, match="non-empty local .ptn model file"):
        check(pte, ".ptn")
    with pytest.raises(ValueError, match="non-empty local .pte model file"):
        check(ptn, ".pte")
    # A DFlash draft is not the model, named or found.
    with pytest.raises(ValueError, match="non-empty local .ptn model file"):
        check(tmp_path / "dflash.ptn", ".ptn")
    ptn.unlink()
    with pytest.raises(ValueError, match="found 0"):
        check(tmp_path, ".ptn")
    with pytest.raises(ValueError, match="Unknown model format"):
        check(pte, ".gguf")


def test_the_smoke_uses_the_servers_draft_names():
    from muse_inference import catalog

    smoke_wheel = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))
    assert (smoke_wheel["MODEL_SUFFIXES"], smoke_wheel["DFLASH_DRAFTS"]) == (catalog.MODEL_SUFFIXES, catalog.DFLASH_DRAFTS)


def sse(*events, done=True):
    lines = ["data: " + json.dumps(event) + "\n\n" for event in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return io.BytesIO("".join(lines).encode())


def test_reassembles_streamed_parallel_tool_calls():
    response = sse(
        {"choices": [{"index": 0, "delta": {"reasoning_content": "checking"}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_a", "function": {"name": "delegate", "arguments": '{"job":'}},
            {"index": 1, "id": "call_b", "function": {"name": "delegate", "arguments": '{"job":'}},
        ]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 1, "function": {"arguments": '"beta"}'}},
            {"index": 0, "function": {"arguments": '"alpha"}'}},
        ]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
    )
    result, first_delta = smoke.stream_response(response)
    assert first_delta is not None
    message = result["choices"][0]["message"]
    assert message["reasoning_content"] == "checking"
    assert smoke.calls_for(message, "delegate", "job", ["alpha", "beta"]) == {
        "alpha": "call_a", "beta": "call_b",
    }
    assert result["usage"]["completion_tokens"] == 20


@pytest.mark.parametrize(("failure", "diagnostic"), [
    ("no_done", "without \\[DONE\\]"), ("error", "Stream error"),
    ("length", "expected finish_reason=stop"), ("no_finish", "expected finish_reason=stop"),
    ("no_usage", "invalid token usage"), ("no_cache_stats", "invalid cached_tokens"),
    ("bad_total", "inconsistent total_tokens"), ("over_limit", "invalid token usage"),
    ("tool_finish_mismatch", "expected finish_reason=tool_calls"),
])
def test_broken_stream_cannot_pass(monkeypatch, failure, diagnostic):
    usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
             "prompt_tokens_details": {"cached_tokens": 90}}
    if failure == "no_cache_stats":
        usage.pop("prompt_tokens_details")
    if failure == "bad_total":
        usage["total_tokens"] = 1
    if failure == "over_limit":
        usage.update(completion_tokens=1000, total_tokens=1100)
    events = [{"choices": [{"index": 0, "delta": {"content": "READY"},
                           "finish_reason": "length" if failure == "length" else "stop"}]}]
    if failure == "no_finish":
        events[0]["choices"][0]["finish_reason"] = None
    if failure == "tool_finish_mismatch":
        events[0]["choices"][0]["delta"]["tool_calls"] = [
            {"index": 0, "id": "call_a", "function": {"name": "lookup", "arguments": "{}"}},
        ]
    if failure != "no_usage":
        events.append({"choices": [], "usage": usage})
    if failure == "error":
        events.append({"error": {"message": "worker died"}})
    server = smoke.Server("http://localhost:8000", "fixture", 10)
    monkeypatch.setattr(server, "request", lambda *args: sse(*events, done=failure != "no_done"))
    with pytest.raises(RuntimeError, match=diagnostic):
        server.chat("broken", "test-session", [{"role": "user", "content": "hi"}], stream=True)
    assert server.active == 0
    assert server.records == []


def test_unicode_and_escaped_arguments_survive_fragmentation():
    value = 'café/"notes"\\draft.txt\nnext'
    arguments = json.dumps({"path": value}, ensure_ascii=False)
    events = [{"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "call", "function": {"name": "read", "arguments": ""}},
    ]}}]}]
    events.extend({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": character}},
    ]}}]} for character in arguments)
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    result, _ = smoke.stream_response(sse(*events))
    message = result["choices"][0]["message"]
    assert smoke.calls_for(message, "read", "path", [value]) == {value: "call"}
    message["tool_calls"][0]["function"]["arguments"] = arguments[:-1]
    with pytest.raises(ValueError):
        smoke.calls_for(message, "read", "path", [value])


def test_wrong_tool_results_and_small_cache_hits_fail():
    with pytest.raises(RuntimeError, match="Wrong final answer"):
        smoke.text_has({"content": "ALPHA-wrong"}, "ALPHA-expected")
    with pytest.raises(RuntimeError, match="prefix reuse"):
        smoke.cached({"label": "warm", "prompt_tokens": 1000, "cached_tokens": 3})
    message = {"tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "delegate", "arguments": '{"job":"alpha"}'}},
        {"id": "b", "type": "function", "function": {"name": "delegate", "arguments": '{"job":"alpha"}'}},
    ]}
    with pytest.raises(RuntimeError, match="Duplicate"):
        smoke.calls_for(message, "delegate", "job", ["alpha", "beta"])


def test_parallel_failure_stops_other_workers_promptly():
    server = smoke.Server("http://localhost:8000", "fixture", 10)
    stopped = []

    def worker(index):
        if index == 1:
            raise RuntimeError("worker failed")
        stopped.append(server.stopping.wait(timeout=5))

    with pytest.raises(RuntimeError, match="worker failed"):
        smoke.parallel(server, 2, worker, [0, 1])
    assert stopped == [True]


def test_local_ptn_smoke_model_needs_no_cuda_data(tmp_path, monkeypatch):
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["check_model"]
    monkeypatch.setattr(sys, "platform", "linux")
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"package")
    # A DFlash draft beside the model is not a second model.
    (tmp_path / "dflash.ptn").write_bytes(b"draft")
    assert check(tmp_path, ".ptn") == check(model, ".ptn") == model
    (tmp_path / "other.ptn").write_bytes(b"program")
    with pytest.raises(ValueError, match="found 2"):
        check(tmp_path, ".ptn")
    (tmp_path / "empty.ptn").touch()
    with pytest.raises(ValueError, match="non-empty"):
        check(tmp_path / "empty.ptn", ".ptn")
