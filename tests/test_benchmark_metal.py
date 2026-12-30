# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

benchmark = runpy.run_path(str(Path(__file__).parents[1] / "scripts/benchmark_metal.py"))
generate = benchmark["generate"]


def worker_with(*frames):
    return SimpleNamespace(
        stdin=io.StringIO(), stdout=io.StringIO("".join(json.dumps(f) + "\n" for f in frames))
    )


DONE = dict(
    request_id=3,
    done=True,
    prompt_tokens=10,
    completion_tokens=2,
    generated_token_ids=[3, 4],
    decode_ms=20,
    decode_tok_s=100,
    prefill_ms=10,
    total_ms=30,
)


def test_raw_generation_uses_worker_counts():
    worker = worker_with({"request_id": 3, "token": "two tokens"}, DONE)
    result = generate(worker, 3, "prompt", 2)
    request = json.loads(worker.stdin.getvalue())
    assert request["op"] == "generate" and request["request_id"] == 3
    assert request["temperature"] == 0 and request["ignore_eos"]
    assert request["max_new_tokens"] == result["tokens"] == 2
    assert result["decode_tps"] == 100 and result["worker_ms"] == 30
    assert result["token_hash"] == generate(worker_with(DONE), 3, "prompt", 2)["token_hash"]


def test_first_text_uses_first_nonempty_stream_frame():
    worker = worker_with(
        {"request_id": 3, "token": ""},
        {"request_id": 3, "token": "first"},
        {"request_id": 3, "token": "second"},
        DONE,
    )
    with patch("time.perf_counter", side_effect=[1.0, 1.25, 1.5]):
        result = generate(worker, 3, "prompt", 2)
    assert result["first_text_ms"] == 250
    assert result["elapsed_s"] == 0.5
    assert generate(worker_with(DONE), 3, "prompt", 2)["first_text_ms"] is None


def test_coding_history_keeps_the_same_question_and_extends_the_prefix():
    history = benchmark["coding_history"]
    question = benchmark["PROMPTS"]["code"]
    assert history(1) == (
        "def transform_0(rows):\n    return [x + 0 for x in rows if x > 0]\n\n" + question
    )
    assert history(312).startswith(history(72).removesuffix(question))
    assert history(312).count("def transform_") == 312
    assert history(312).endswith(question)
    with pytest.raises(ValueError, match="positive"):
        history(0)


@pytest.mark.parametrize(
    "frames",
    [
        [],
        [{"error": "bad request"}],
        [dict(DONE, request_id=4)],
        [dict(DONE, completion_tokens=1)],
        [dict(DONE, generated_token_ids=[3])],
        [dict(DONE, reused_prompt_tokens=1)],
        [dict(DONE, cancelled=True)],
    ],
)
def test_reject_incomparable_runs(frames):
    with pytest.raises(RuntimeError):
        generate(worker_with(*frames), 3, "prompt", 2)


def test_memory_profile_can_record_reuse():
    result = generate(
        worker_with(dict(DONE, reused_prompt_tokens=9)), 3, "prompt", 2, allow_reuse=True
    )
    assert result["reused_prompt_tokens"] == 9


@pytest.mark.parametrize("cache", [False, True])
def test_single_q4_worker_options(cache):
    with patch("subprocess.Popen") as launch:
        worker = launch.return_value.__enter__.return_value
        worker.stdout = io.StringIO('{"ready":true}\n')
        worker.returncode = 0
        with benchmark["raw_worker"]("worker", "model", 15, single_q4=True, cache=cache):
            command = launch.call_args.args[0]
            assert {
                "--max_session_tokens=65536",
                "--max_sessions=1",
                "--max_inflight_requests=1",
                "--max_decode_sequences=1",
                "--kv_storage=q4_gs32_zpf16",
                "--dflash",
                "--dflash_n_draft=15",
                f"--prefix_cache_entries={int(cache)}",
            } <= set(command)
            assert ("--prefix_checkpoint_prompt_end=initial" in command) == cache
        worker.stdin.close.assert_called_once()
        worker.wait.assert_called_once()
