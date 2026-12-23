# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Synchronous Python client for a running muse-inference server."""

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

from .constants import TIMINGS_HEADER

_MAX_MEDIA_BYTES = 20 * 1024 * 1024


def _read_media(source: str | Path | bytes, file_type: str, kind: str) -> bytes:
    if isinstance(source, bytes):
        data = source
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise ValueError(f"Expected a local {file_type} file: {path}")
        with path.open("rb") as file:
            data = file.read(_MAX_MEDIA_BYTES + 1)
    if len(data) > _MAX_MEDIA_BYTES:
        raise ValueError(f"{kind} exceeds the 20 MiB limit.")
    return data


class Client:
    """Connect to the OpenAI-compatible API exposed by `muse-inference serve`."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = 300.0,
        timings: bool = False,
    ):
        if base_url is None:
            base_url = os.environ.get("MUSE_INFERENCE_BASE_URL", "http://127.0.0.1:8000/v1")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.timings = timings

    @staticmethod
    def image_part(image: str | Path | bytes) -> dict[str, Any]:
        """Make an OpenAI image_url part from a local JPEG/PNG file or its encoded bytes."""
        data = _read_media(image, "JPEG or PNG", "Image")
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        else:
            raise ValueError("Expected JPEG or PNG image data.")
        encoded = base64.b64encode(data).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}

    @staticmethod
    def video_part(video: str | Path | bytes) -> dict[str, Any]:
        """Make an OpenAI video_url part from a local MP4 file or its encoded bytes."""
        data = _read_media(video, "MP4", "Video")
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise ValueError("Expected MP4 video data.")
        encoded = base64.b64encode(data).decode("ascii")
        return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}}

    def generate(
        self,
        prompt: str,
        *,
        image: str | Path | bytes | None = None,
        video: str | Path | bytes | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a prompt with an optional image and video, then return the assistant text."""
        messages: list[dict[str, Any]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        parts = []
        if image is not None:
            parts.append(self.image_part(image))
        if video is not None:
            parts.append(self.video_part(video))
        content = [*parts, {"type": "text", "text": prompt}] if parts else prompt
        messages.append({"role": "user", "content": content})
        options = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        completion = self.chat(messages, **options)
        return completion["choices"][0]["message"].get("content") or ""

    def chat(self, messages: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
        """Submit a message history and return the full chat completion as a dict."""
        import httpx

        if options.get("stream"):
            raise ValueError("Client.chat() requires stream=False.")
        body = {**options, "messages": messages}
        if self.model is not None:
            body.setdefault("model", self.model)
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers={TIMINGS_HEADER: "1"} if self.timings else None,
                timeout=self.timeout,
                trust_env=False,
            )
        except httpx.ConnectError as error:
            raise httpx.ConnectError(
                f"Could not connect to {self.base_url}. Start `muse-inference serve` "
                "or check the client's base_url.",
                request=error.request,
            ) from error
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            try:
                body = response.json()
            except ValueError:
                raise error from None
            detail = body.get("error") if isinstance(body, dict) else None
            message = detail.get("message") if isinstance(detail, dict) else None
            if not isinstance(message, str) or not message.strip():
                raise
            raise httpx.HTTPStatusError(
                f"{error}\nServer: {message.strip()}", request=error.request, response=response
            ) from None
        completion = response.json()
        if self.timings:
            fields = []
            # Timing metadata is optional: a bad header must not hide a valid completion.
            try:
                timings = json.loads(response.headers[TIMINGS_HEADER])
                if not isinstance(timings, dict):
                    raise ValueError("Expected a timing object")
                for key, label, unit in (
                    ("ttft_ms", "TTFT", "ms"),
                    ("prefill_tok_s", "prefill", "tok/s"),
                    ("decode_tok_s", "decode", "tok/s"),
                ):
                    value = timings.get(key)
                    fields.append(f"{label} {value:.1f} {unit}" if value is not None else f"{label} n/a")
            except (KeyError, ValueError, TypeError, OverflowError):
                fields = ["server timings unavailable"]
            else:
                completion["timings"] = timings
            print(" | ".join(fields), file=sys.stderr)
        return completion
