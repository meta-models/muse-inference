# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Expose the serving adapter's per-turn HUD measurements on timed requests."""

import json
import logging
from contextvars import ContextVar

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .constants import LEGACY_TIMINGS_HEADER, TIMINGS_HEADER

_request: ContextVar[Scope | None] = ContextVar("muse_inference_timed_request", default=None)
# A child of uvicorn's server log, so turn lines print with the server's own messages.
log = logging.getLogger("uvicorn.error.timings")


def _round(value, digits=1):
    return None if value is None else round(value, digits)


def turn_record(turn) -> dict:
    """The worker's measurements of one finished turn, as ``--log-timings`` logs them."""
    ttft = None if turn.first_output is None else (turn.first_output - turn.started) * 1000
    total = None if turn.ended is None else (turn.ended - turn.started) * 1000
    return {
        "turn": turn.number,
        "session": turn.session_id,
        "state": turn.state,
        "prompt_tokens": turn.prompt_tokens,
        "reused_prompt_tokens": turn.reused_tokens,
        "completion_tokens": turn.output_tokens,
        "ttft_ms": _round(ttft),
        "prefill_tok_s": _round(turn.prefill_rate),
        "decode_tok_s": _round(turn.decode_rate, 2),
        "total_ms": _round(total),
    }


class RequestMetrics:
    """Keep the HUD collector and associate its turn with the requesting client.

    With ``log_timings`` every turn is measured, and each finished turn logs one
    ``turn timings {json}`` line (``turn_record``) to the server log."""

    def __init__(self, metrics, hud_enabled: bool, log_timings: bool = False):
        self.metrics = metrics
        self.hud_enabled = hud_enabled
        self.log_timings = log_timings

    def begin(self, session_id):
        scope = _request.get()
        if scope is None and not (self.hud_enabled or self.log_timings):
            return None
        turn = self.metrics.begin(session_id)
        if scope is not None:
            scope["muse_inference.turn"] = turn
        return turn

    def finish(self, turn, state: str = "done") -> None:
        already = turn is None or turn.ended is not None
        self.metrics.finish(turn, state)
        if self.log_timings and not already:
            log.info("turn timings %s", json.dumps(turn_record(turn)))

    def __getattr__(self, name):
        return getattr(self.metrics, name)


class TimingHeaders:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["path"] != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        requested = [name for name in (TIMINGS_HEADER, LEGACY_TIMINGS_HEADER) if headers.get(name) == "1"]
        if not requested:
            await self.app(scope, receive, send)
            return

        async def send_with_timings(message: Message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                turn = scope.get("muse_inference.turn")
                # Non-streaming completions finish before their response headers are sent.
                if turn is not None and turn.ended is not None:
                    ttft = (
                        None
                        if turn.first_output is None
                        else (turn.first_output - turn.started) * 1000
                    )
                    values = {
                        "ttft_ms": ttft,
                        "prefill_tok_s": turn.prefill_rate,
                        "decode_tok_s": turn.decode_rate,
                    }
                    timing = json.dumps({key: value for key, value in values.items() if value is not None})
                    response = MutableHeaders(scope=message)
                    for name in requested:
                        response[name] = timing
            await send(message)

        token = _request.set(scope)
        try:
            await self.app(scope, receive, send_with_timings)
        finally:
            _request.reset(token)
