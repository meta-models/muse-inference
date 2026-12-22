# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Beta fixes for the pinned ExecuTorch serving sources, applied to the staged copy only.

The ExecuTorch submodule is never edited. While stage.py copies the serving sources into
muse_inference/_vendor, each fix below replaces exact text of the pinned file. Every `old`
text must occur exactly once; when the pin moves and the file changes, staging stops with
an error instead of building a half-fixed copy. A file that is no longer there gets no fix,
and provenance.json then lacks the fix id. Drop a fix here once the pinned ExecuTorch
carries it.

Each entry maps (destination, relative path) to a list of (fix id, old, new). The fix id names
the upstream muse-inference issue; stage.py records the applied ids in provenance.json.
"""

from __future__ import annotations

from pathlib import Path

# meta-models/muse-inference#96: with tools in the request, _stream_tool_response() forwarded
# only reasoning deltas, so the visible answer reached the client as one chunk at the end.
# Forward content deltas as well and send only the unstreamed rest afterwards, exactly as the
# pinned code already does for reasoning. Streamed content ends before the first special token
# (and holds back text that may begin one), so nothing the buffered extraction scrubs reaches
# the client. Requests with stop strings keep the buffered path, because a stop can end the
# visible content after text was already parsed.
_ISSUE_96 = "muse-inference#96"

FIXES: dict[tuple[str, str], list[tuple[str, str, str]]] = {
    ("llm_server", "serving_chat.py"): [
        (
            _ISSUE_96,
            "    remaining_reasoning: Optional[str] = None\n",
            "    remaining_reasoning: Optional[str] = None\n"
            "    remaining_content: Optional[str] = None\n",
        ),
        (
            _ISSUE_96,
            "        parts, reasoning_parts = [], []\n"
            "        parser = (\n"
            "            self._tool_reasoning_parser_factory()\n",
            "        parts, reasoning_parts = [], []\n"
            "        content_parts, content_held = [], \"\"\n"
            "        content_specials = [token for token in self._content_specials if token]\n"
            "        stream_content = not self._request_stops(req)\n"
            "        parser = (\n"
            "            self._tool_reasoning_parser_factory()\n",
        ),
        (
            _ISSUE_96,
            "                yield DeltaMessage(reasoning_content=delta.reasoning_content)\n"
            "        response.tool_calls, response.reasoning, response.content = (\n",
            "                yield DeltaMessage(reasoning_content=delta.reasoning_content)\n"
            "            if delta.content and stream_content:\n"
            "                content_held += delta.content\n"
            "                cut = _earliest_stop(content_held, content_specials)\n"
            "                end = (\n"
            "                    _safe_emit_end(content_held, content_specials)\n"
            "                    if cut is None\n"
            "                    else cut\n"
            "                )\n"
            "                # Trailing whitespace waits for the text after it: the buffered\n"
            "                # extraction drops it when the content ends there.\n"
            "                safe = content_held[:end].rstrip()\n"
            "                content_held = content_held[len(safe) :]\n"
            "                stream_content = cut is None\n"
            "                if safe:\n"
            "                    content_parts.append(safe)\n"
            "                    yield DeltaMessage(content=safe)\n"
            "        response.tool_calls, response.reasoning, response.content = (\n",
        ),
        (
            _ISSUE_96,
            '                logger.warning("Streamed reasoning differs from buffered extraction")\n'
            "                response.reasoning = emitted\n",
            '                logger.warning("Streamed reasoning differs from buffered extraction")\n'
            "                response.reasoning = emitted\n"
            "        response.remaining_content = response.content\n"
            '        streamed_content = "".join(content_parts)\n'
            "        if streamed_content:\n"
            '            if (response.content or "").startswith(streamed_content):\n'
            "                response.remaining_content = (\n"
            "                    response.content[len(streamed_content) :] or None\n"
            "                )\n"
            "            else:\n"
            "                # The client already holds the streamed text: keep the turn consistent\n"
            "                # with it, as the reasoning branch above does.\n"
            '                logger.warning("Streamed content differs from buffered extraction")\n'
            "                response.content = streamed_content\n"
            "                response.remaining_content = None\n",
        ),
        (
            _ISSUE_96,
            "        remaining_tool_reasoning = None\n",
            "        remaining_tool_reasoning = None\n"
            "        remaining_tool_content = None\n",
        ),
        (
            _ISSUE_96,
            "                remaining_tool_reasoning = response.remaining_reasoning\n",
            "                remaining_tool_reasoning = response.remaining_reasoning\n"
            "                remaining_tool_content = response.remaining_content\n",
        ),
        (
            _ISSUE_96,
            "            remaining_tool_reasoning if use_tools else reasoning,\n"
            "            content,\n",
            "            remaining_tool_reasoning if use_tools else reasoning,\n"
            "            remaining_tool_content if use_tools else content,\n",
        ),
    ],
}


def apply(destination: str, relative: Path, text: str, applied: set[str]) -> str:
    """Return `text` with the fixes for this staged file applied, adding their ids to `applied`."""
    for fix, old, new in FIXES.get((destination, relative.as_posix()), ()):
        if text.count(old) != 1:
            raise ValueError(
                f"ExecuTorch {destination}/{relative.as_posix()} changed; review beta fix {fix}: "
                f"{old.strip().splitlines()[0]}"
            )
        text = text.replace(old, new)
        applied.add(fix)
    return text
