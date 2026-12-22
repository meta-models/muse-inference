# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from muse_inference.timings import RequestMetrics, TimingHeaders
from starlette.datastructures import Headers


def test_concurrent_completions_return_their_own_worker_stats():
    class Metrics:
        def begin(self, session_id):
            return SimpleNamespace(
                started=2, first_output=2.25, ended=None, prefill_rate=None, decode_rate=None
            )

    metrics = RequestMetrics(Metrics(), hud_enabled=False)

    async def app(scope, receive, send):
        turn = metrics.begin(None)
        if turn is not None:
            await asyncio.sleep(0)
            turn.decode_rate = scope["rate"]
            turn.ended = 3
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def check(rate, name="x-muse-inference-timings"):
        async def inspect(message):
            header = Headers(raw=message["headers"]).get(name)
            if rate is None:
                assert header is None
            else:
                assert json.loads(header) == {"ttft_ms": 250, "decode_tok_s": rate}

        headers = [] if rate is None else [(name.encode(), b"1")]
        scope = {"type": "http", "path": "/v1/chat/completions", "headers": headers, "rate": rate}
        await TimingHeaders(app)(scope, None, inspect)

    async def run():
        await asyncio.gather(check(21), check(None), check(42, "x-glimmer-timings"))

    asyncio.run(run())


EXPECTED_RECORD = {
    "turn": 7, "session": "s1", "state": "done", "prompt_tokens": 622, "reused_prompt_tokens": 0,
    "completion_tokens": 512, "ttft_ms": 250.0, "prefill_tok_s": 1949.8, "decode_tok_s": 27.88, "total_ms": 2500.0,
}


@contextmanager
def _logged():
    """The timing log's messages, read from the logger itself: a uvicorn server started by
    another test may stop records from reaching the root logger."""
    messages = []
    handler = logging.Handler(logging.INFO)
    handler.emit = lambda record: messages.append(record.getMessage())
    log = logging.getLogger("uvicorn.error.timings")
    level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        yield messages
    finally:
        log.removeHandler(handler)
        log.setLevel(level)


def _complete(turn):
    turn.first_output = turn.started + 0.25
    turn.prompt_tokens, turn.reused_tokens, turn.output_tokens = 622, 0, 512
    turn.prefill_rate, turn.decode_rate = 1949.77, 27.875


def test_log_timings_logs_each_finished_turn_once():
    class Metrics:
        def begin(self, session_id):
            return SimpleNamespace(
                number=7, session_id=session_id, state="waiting", started=10.0, first_output=None, ended=None,
                prompt_tokens=None, reused_tokens=None, output_tokens=None, prefill_rate=None, decode_rate=None,
            )

        def finish(self, turn, state="done"):
            if turn.ended is None:
                turn.ended, turn.state = 12.5, state

    metrics = RequestMetrics(Metrics(), hud_enabled=False, log_timings=True)
    # Measured without the HUD or a timing header.
    turn = metrics.begin("s1")
    assert turn is not None
    _complete(turn)
    with _logged() as lines:
        metrics.finish(turn)
        metrics.finish(turn)
    (line,) = lines
    assert line.startswith("turn timings ")
    assert json.loads(line.removeprefix("turn timings ")) == EXPECTED_RECORD


def test_log_timings_reads_the_hud_turn(monkeypatch):
    hud = pytest.importorskip("muse_inference._vendor.llm_server.hud.metrics")
    metrics = RequestMetrics(hud.Metrics(), hud_enabled=False, log_timings=True)
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(hud.time, "monotonic", lambda: next(clock))
    turn = metrics.begin("s1")
    turn.number = 7
    _complete(turn)
    with _logged() as lines:
        metrics.finish(turn)
    (line,) = lines
    assert json.loads(line.removeprefix("turn timings ")) == EXPECTED_RECORD


def test_untimed_requests_are_not_measured_without_the_hud_or_log_timings():
    collector = Mock()
    metrics = RequestMetrics(collector, hud_enabled=False)
    assert metrics.begin(None) is None
    collector.begin.assert_not_called()
    with _logged() as lines:
        metrics.finish(SimpleNamespace(ended=None))
    assert not lines
