#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Time single-stream Glimmer 1.5 generation directly over the Metal worker's JSONL protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizers/glimmer_1_5"
SINGLE_Q4_FLAGS = [
    "--max_sessions=1",
    "--max_decode_sequences=1",
    "--max_inflight_requests=1",
    "--kv_storage=q4_gs32_zpf16",
]
PROMPTS = {
    "code": "Write a Python function that merges overlapping intervals and provide a test suite with five edge cases.",
    "prose": "Explain how ocean tides work, including the difference between spring tides and neap tides, for a curious high school student.",
    "sequence": "Output a numbered list of the first 100 squares, one per line, in the format 1 * 1 = 1.",
    "debug": "Explain why a Python asyncio service can stall even with many concurrent tasks. Give two small examples with corrected code and explain how to diagnose each.",
    "story": "Write a 600-word mystery set at a deserted railway station, told through the entries of a lost property log. Include an unexpected but fair twist.",
}


def coding_history(count):
    """Reproduce the synthetic coding histories from the M5 Max profiles."""
    if count < 1:
        raise ValueError("History length must be positive")
    return (
        "".join(
            f"def transform_{i}(rows):\n    return [x + {i % 37} for x in rows if x > {i % 13}]\n\n"
            for i in range(count)
        )
        + PROMPTS["code"]
    )


def read_frame(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("Worker closed stdout. Check its stderr for the failure.")
    frame = json.loads(line)
    if "error" in frame:
        raise RuntimeError(frame["error"])
    return frame


def generate(worker, request_id, prompt, tokens, *, allow_reuse=False):
    request = dict(
        op="generate",
        request_id=request_id,
        prompt=prompt,
        max_new_tokens=tokens,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        seed=0,
        stop=[],
        ignore_eos=True,
    )
    payload = json.dumps(request) + "\n"
    first_text_ms = None
    start = time.perf_counter()
    worker.stdin.write(payload)
    worker.stdin.flush()
    while True:
        frame = read_frame(worker)
        if frame.get("request_id") != request_id:
            raise RuntimeError("Unexpected worker request ID")
        if first_text_ms is None and frame.get("token"):
            first_text_ms = (time.perf_counter() - start) * 1000
        if frame.get("done"):
            break
    elapsed = time.perf_counter() - start
    if not allow_reuse and frame.get("reused_prompt_tokens", 0):
        raise RuntimeError("Unexpected prompt reuse")
    if (
        frame.get("completion_tokens") != tokens
        or frame.get("cancelled")
        or len(frame.get("generated_token_ids", [])) != tokens
    ):
        raise RuntimeError("Expected a complete fixed-length generation")
    ids = frame["generated_token_ids"]
    return dict(
        prompt_tokens=frame["prompt_tokens"],
        reused_prompt_tokens=frame.get("reused_prompt_tokens", 0),
        tokens=tokens,
        prefill_ms=frame["prefill_ms"],
        first_text_ms=first_text_ms,
        decode_ms=frame["decode_ms"],
        decode_tps=frame["decode_tok_s"],
        worker_ms=frame["total_ms"],
        elapsed_s=elapsed,
        request_tps=tokens / elapsed,
        token_hash=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
    )


@contextmanager
def raw_worker(binary, model, draft, *, single_q4=False, cache=False):
    command = [
        str(binary),
        f"--pte={model}",
        f"--tokenizer={TOKENIZER / 'tokenizer.json'}",
        f"--max_session_tokens={65536 if single_q4 else 1048576}",
        f"--prefix_cache_entries={int(cache)}",
    ]
    if cache:
        command.append("--prefix_checkpoint_prompt_end=initial")
    if single_q4:
        command.extend(SINGLE_Q4_FLAGS)
    if draft:
        command.extend(["--dflash", f"--dflash_n_draft={draft}"])
    env = os.environ.copy()
    env.setdefault("ET_MLX_ENABLE_HELION_CACHE_KERNELS", "1")
    env.setdefault("ET_MLX_ENABLE_HELION_LINEAR_KERNELS", "1")
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as worker:
        try:
            if not read_frame(worker).get("ready"):
                raise RuntimeError("Expected a ready worker")
            yield worker
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.kill()
                raise
        if worker.returncode:
            raise RuntimeError(f"Worker exited with status {worker.returncode}")


def benchmark(args, draft, prompts):
    elapsed = decode = 0.0
    measured = 0
    with raw_worker(args.worker, args.model, draft, single_q4=args.single_q4) as worker:
        for repeat in range(args.repeats + 1):
            for index, (name, prompt) in enumerate(prompts.items()):
                result = generate(worker, repeat * len(prompts) + index + 1, prompt, args.tokens)
                print(
                    json.dumps(dict(draft=draft, repeat=repeat, prompt=name, **result)),
                    flush=True,
                )
                if repeat:
                    elapsed += result["elapsed_s"]
                    decode += result["decode_ms"] / 1000
                    measured += 1
    tokens = measured * args.tokens
    print(
        f"draft={draft}  {measured} timed requests  "
        f"{tokens / decode:.2f} decode tokens/s  {tokens / elapsed:.2f} tokens/s including prefill",
        file=sys.stderr,
    )


def render_prompts(prompts, date="2026-12-29"):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    return {
        name: tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
            current_date=date,
        )
        for name, text in prompts.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="Default is the cached metal-int4-text model.pte"
    )
    parser.add_argument(
        "--worker", type=Path, help="Default is the installed muse-inference worker"
    )
    parser.add_argument(
        "--draft",
        nargs="+",
        type=int,
        choices=range(16),
        default=[7, 15],
        help="Proposal counts to test in order. Here 0 disables DFlash.",
    )
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument(
        "--single-q4",
        action="store_true",
        help="Use one session, a 65536-token context and q4_gs32_zpf16 KV storage.",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed passes after one warmup pass")
    parser.add_argument("--date", default="2026-12-29", help="Fixed system prompt date")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--prompt", nargs="+", choices=PROMPTS)
    workload.add_argument(
        "--history-functions",
        nargs="+",
        type=int,
        metavar="COUNT",
        help="Prepend COUNT synthetic functions to the code prompt for each supplied count.",
    )
    args = parser.parse_args()
    if args.tokens <= 1 or args.repeats < 1:
        parser.error("Need at least two tokens and one timed repeat")
    if args.history_functions and min(args.history_functions) < 1:
        parser.error("--history-functions requires positive counts")
    if args.worker is None:
        from muse_inference.resources import native_dir

        args.worker = native_dir() / "muse_glimmer_batching_worker"
    if args.model is None:
        model = try_to_load_from_cache(
            "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch", "metal-int4-text/model.pte"
        )
        if not isinstance(model, str):
            parser.error("No cached Glimmer 1.5 Metal text model. Pass --model PATH.")
        args.model = Path(model)
    if args.history_functions:
        selected = {f"code-{n}": coding_history(n) for n in args.history_functions}
    else:
        selected = {name: PROMPTS[name] for name in args.prompt or PROMPTS}
    prompts = render_prompts(selected, args.date)
    for draft in args.draft:
        benchmark(args, draft, prompts)


if __name__ == "__main__":
    main()
