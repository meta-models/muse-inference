# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest

pytest.importorskip("muse_inference._vendor")
from muse_inference import responses  # noqa: E402


async def chunks(*payloads):
    for payload in payloads:
        yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


async def collect(*payloads):
    return [
        json.loads(event.split("data: ", 1)[1])
        async for event in responses._stream(chunks(*payloads), "model")
    ]


def test_streamed_function_call_round_trip():
    call = {"index": 0, "id": "call_1", "function": {"name": "weather", "arguments": '{"city":'}}
    tail = {"index": 0, "function": {"arguments": '"Paris"}'}}
    events = asyncio.run(
        collect(
            {"choices": [{"delta": {"tool_calls": [call]}}]},
            {"choices": [{"delta": {"tool_calls": [tail]}, "finish_reason": "tool_calls"}]},
        )
    )
    assert [e["type"] for e in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    item = events[-1]["response"]["output"][0]
    assert item["arguments"] == events[-3]["arguments"] == '{"city":"Paris"}'
    assert item["id"] == events[3]["item_id"] == events[4]["item_id"]
    assert item["call_id"] == "call_1"
    request = responses.convert(
        {
            "model": "model",
            "input": [
                item,
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"},
            ],
        }
    )
    assert request.messages[0].tool_calls[0].id == request.messages[1].tool_call_id


def test_length_and_error_are_not_success():
    events = asyncio.run(
        collect({"choices": [{"delta": {"content": "A"}, "finish_reason": "length"}]})
    )
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["incomplete_details"]["reason"] == "max_output_tokens"
    for payload in ({"error": {"message": "generation failed"}}, {"choices": []}):
        events = asyncio.run(collect(payload))
        assert events[-1]["type"] == "response.failed"


def test_closing_stream_releases_source():
    async def check():
        closed = asyncio.Event()

        async def source():
            try:
                yield ": keep-alive\n\n"
            finally:
                closed.set()

        stream = responses._stream(source(), "model")
        async for event in stream:
            if event.startswith(":"):
                break
        await stream.aclose()
        assert closed.is_set()

    asyncio.run(check())


def test_responses_and_chat_share_one_admission_limit():
    async def check():
        started, release = asyncio.Event(), asyncio.Event()

        async def app(scope, receive, send):
            assert scope["path"] == "/v1/responses"
            started.set()
            await release.wait()

        admit = responses._shared_admission(
            app, active=1, queued=0, max_bytes=100, upload_timeout=1
        )

        async def receive():
            return {"type": "http.request", "body": b"{}"}

        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "headers": []}
        first = asyncio.create_task(admit(dict(scope, path="/v1/responses"), receive, send))
        try:
            await started.wait()
            await admit(dict(scope, path="/v1/chat/completions"), receive, send)
            assert sent[0]["status"] == 429
            assert (b"retry-after", b"1") in sent[0]["headers"]
        finally:
            release.set()
            await first

    asyncio.run(asyncio.wait_for(check(), 5))


def test_convert_enables_reasoning_and_honours_opt_outs():
    base = {"model": "model", "input": "Hi"}
    assert responses.convert(base).include_reasoning is True
    assert responses.convert({**base, "reasoning": {"summary": "none"}}).include_reasoning is False
    assert responses.convert({**base, "reasoning": {"exclude": True}}).include_reasoning is False
    assert responses.convert({**base, "reasoning": {"exclude": False}}).include_reasoning is True
    assert responses.convert({**base, "reasoning": {"summary": "auto"}}).include_reasoning is True
    assert responses.convert({**base, "reasoning": {"effort": "low"}}).reasoning_effort == "low"
    with pytest.raises(ValueError, match="reasoning.exclude"):
        responses.convert({**base, "reasoning": {"exclude": "yes"}})
    with pytest.raises(ValueError, match="reasoning must be an object"):
        responses.convert({**base, "reasoning": "high"})


def test_convert_carries_reasoning_summary_into_history():
    request = responses.convert(
        {
            "model": "model",
            "input": [
                {
                    "type": "reasoning",
                    "summary": [
                        {"type": "summary_text", "text": "plan"},
                        {"type": "summary_text", "text": "more"},
                    ],
                },
                {"type": "message", "role": "assistant", "content": "Answer"},
                {"type": "message", "role": "user", "content": "Next"},
            ],
        }
    )
    assert request.messages[0].reasoning_content == "plan\nmore"
    assert request.messages[1].reasoning_content is None


def test_convert_keeps_one_assistant_turn_with_reasoning_once():
    request = responses.convert(
        {
            "model": "model",
            "input": [
                {"role": "user", "content": "Weather?"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking."}],
                },
                {"type": "function_call", "call_id": "c1", "name": "weather", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "time", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "Sunny"},
                {"type": "function_call_output", "call_id": "c2", "output": "Noon"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "answer"}]},
                {"type": "message", "role": "assistant", "content": "Sunny at noon."},
            ],
        }
    )
    roles = [m.role for m in request.messages]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]
    turn = request.messages[1]
    assert turn.content == "Checking."
    assert turn.reasoning_content == "plan"
    assert [c.id for c in turn.tool_calls] == ["c1", "c2"]
    assert request.messages[4].reasoning_content == "answer"
    reasoning = [m.reasoning_content for m in request.messages if m.reasoning_content]
    assert reasoning == ["plan", "answer"]


def test_convert_accepts_null_text_format():
    for text in ({"format": None}, {"format": {"type": "text"}}, {"verbosity": "low"}, None):
        assert responses.convert({"model": "model", "input": "Hi", "text": text}).messages
    with pytest.raises(ValueError, match="Structured output"):
        responses.convert(
            {"model": "model", "input": "Hi", "text": {"format": {"type": "json_schema"}}}
        )


def test_streamed_reasoning_events():
    events = asyncio.run(
        collect(
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"reasoning_content": "ing"}}]},
            {"choices": [{"delta": {"content": "Hello"}, "finish_reason": "stop"}]},
        )
    )
    assert [e["type"] for e in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.delta",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert events[4]["delta"] == "think" and events[5]["delta"] == "ing"
    assert events[9]["text"] == "thinking"
    assert events[9]["output_index"] == 0 and events[9]["item_id"] == events[2]["item"]["id"]
    assert events[-1]["response"]["output"][0] == {
        "type": "reasoning",
        "id": events[2]["item"]["id"],
        "summary": [{"type": "summary_text", "text": "thinking"}],
        "status": "completed",
    }
    assert events[-1]["response"]["output"][1]["content"][0]["text"] == "Hello"


def test_completed_response_includes_reasoning_first():
    response = responses._completed(
        {
            "model": "model",
            "choices": [
                {
                    "message": {"reasoning_content": "plan", "content": "Answer"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    )
    assert response["output"][0]["type"] == "reasoning"
    assert response["output"][0]["summary"] == [{"type": "summary_text", "text": "plan"}]
    assert response["output"][0]["status"] == "completed"
    assert response["output"][1]["type"] == "message"
