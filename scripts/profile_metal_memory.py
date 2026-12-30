#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Sample a single Metal worker on macOS with a 64K context, Q4 KV and one prefix snapshot."""

import argparse
import ctypes
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark_metal import PROMPTS, generate, raw_worker, render_prompts
from huggingface_hub import try_to_load_from_cache


class RUsageV4(ctypes.Structure):
    # sys/resource.h, macOS. Keep the entire buffer, including unused fields.
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("cpu_and_faults", ctypes.c_uint64 * 6),
        ("resident", ctypes.c_uint64),
        ("footprint", ctypes.c_uint64),
        ("timings_and_io", ctypes.c_uint64 * 20),
        ("lifetime_peak", ctypes.c_uint64),
        ("counters", ctypes.c_uint64 * 6),
    ]


def read_usage(lib, pid):
    usage = RUsageV4()
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return usage


def profile(lib, worker, request, prompt, count):
    stop = threading.Event()

    def poll():
        samples = []
        while not stop.wait(0.01):
            samples.append((time.monotonic(), read_usage(lib, worker.pid)))

        return samples

    with ThreadPoolExecutor(max_workers=1) as pool:
        sampling = pool.submit(poll)
        start = time.monotonic()
        try:
            result = generate(worker, request, prompt, count, allow_reuse=True)
        finally:
            stop.set()
        samples = sampling.result()
    # Approximate the start of decode from the worker's prefill duration.
    cutoff = start + result["prefill_ms"] / 1000
    decode = [usage.footprint for timestamp, usage in samples if timestamp > cutoff]
    if not decode:
        raise RuntimeError("No decode samples collected")
    return dict(
        decode_median_bytes=statistics.median(decode),
        decode_peak_bytes=max(decode),
        request_peak_bytes=max(u.footprint for _, u in samples),
        lifetime_peak_bytes=read_usage(lib, worker.pid).lifetime_peak,
        request_median_rss_bytes=statistics.median(u.resident for _, u in samples),
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--draft", nargs="+", type=int, choices=range(1, 16), default=[7, 15])
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("proc_pid_rusage requires macOS")
    model = args.model or try_to_load_from_cache(
        "meta-models/Muse-Glimmer-1.5-30B-ExecuTorch", "metal-int4-text/model.pte"
    )
    if not isinstance(model, (str, Path)):
        parser.error("Pass --model PATH to specify a local model.pte")

    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    long_prompt = "def count(sequence):\n    return len(sequence)\n\n" * 205 + PROMPTS["code"]
    prompts = render_prompts({**PROMPTS, "long": long_prompt})
    schedule = [
        ("code", 96),
        ("code", 128),
        *[(name, 128) for name in PROMPTS],
        ("long", 64),
        ("long", 96),
    ]
    for draft in args.draft:
        with raw_worker(args.worker, model, draft, single_q4=True, cache=True) as worker:
            for request, (name, count) in enumerate(schedule, 1):
                result = profile(lib, worker, request, prompts[name], count)
                print(
                    json.dumps(dict(draft=draft, request=request, prompt=name, **result)),
                    flush=True,
                )


if __name__ == "__main__":
    main()
