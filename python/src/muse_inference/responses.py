# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Stateless Responses API for text and client-side function calls."""

import json
import time
import uuid
from contextlib import aclosing

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware import Middleware
from starlette.routing import get_route_path

from ._vendor.llm_server.chat_admission import ChatAdmission
from ._vendor.llm_server.protocol import ChatCompletionRequest
from ._vendor.llm_server.server import _chat_response


def _shared_admission(app, **options):
    """Use one upload limit, queue and lease for both routes, through stream cleanup.

    The pinned ChatAdmission checks the chat path before accepting a request.
    Alias only for that check and restore the original scope before routing.
    """

    async def dispatch(scope, receive, send):
        await app(scope.get("muse.responses_scope", scope), receive, send)

    admission = ChatAdmission(dispatch, **options)

    async def admit(scope, receive, send):
        if scope["type"] == "http" and get_route_path(scope) == "/v1/responses":
            scope = {
                **scope,
                "path": scope.get("root_path", "") + "/v1/chat/completions",
                "muse.responses_scope": scope,
            }
        await admission(scope, receive, send)

    return admit


def install(app: FastAPI):
    for index, layer in enumerate(app.user_middleware):
        if layer.cls is ChatAdmission:
            app.user_middleware[index] = Middleware(_shared_admission, **layer.kwargs)
            break
    else:
        raise RuntimeError("Responses requires the batching server's chat admission middleware")

    @app.post("/v1/responses")
    async def responses(request: Request, body: dict):
        try:
            req = convert(body)
        except (TypeError, KeyError, AttributeError, ValueError) as exc:
            message = str(exc) if type(exc) is ValueError else "Invalid Responses input"
            return JSONResponse(
                {"error": {"message": message, "type": "invalid_request_error"}}, 400
            )

        result = await _chat_response(app, request, req)
        if result.status_code != 200:
            return result
        if req.stream:
            # Keep the server's response object: its ASGI lifecycle owns cancellation,
            # metrics, heartbeat shutdown and worker cleanup.
            result.body_iterator = _stream(result.body_iterator, req.model)
            return result
        return JSONResponse(_completed(json.loads(result.body)))


def uid(prefix):
    return prefix + "_" + uuid.uuid4().hex


def text_parts(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or any(
        p.get("type") not in ("input_text", "output_text", "text") for p in value
    ):
        raise ValueError("Only text content is supported")
    return "\n".join(p["text"] for p in value)


def convert(body):
    if (
        body.get("previous_response_id")
        or body.get("store")
        or body.get("conversation")
        or body.get("background")
    ):
        raise ValueError(
            "Send full input history with store=false. Background responses are unsupported."
        )
    if ((body.get("text") or {}).get("format") or {}).get("type", "text") != "text":
        raise ValueError("Structured output is not supported")
    if not isinstance(body.get("model"), str) or not body["model"]:
        raise ValueError("model is required")
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream must be a boolean")
    messages = []
    if body.get("instructions"):
        messages.append(dict(role="system", content=text_parts(body["instructions"])))
    items = body["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a text string or nonempty input list")
    pending_reasoning = None
    for item in items:
        kind = item.get("type", "message")
        if kind == "reasoning":
            pending_reasoning = _reasoning_text(item) or pending_reasoning
            continue
        if kind == "message":
            message = dict(role=item["role"], content=text_parts(item["content"]))
            if item["role"] == "assistant" and pending_reasoning:
                message["reasoning_content"] = pending_reasoning
            pending_reasoning = None
            messages.append(message)
        elif kind == "function_call":
            call = dict(
                id=item["call_id"],
                type="function",
                function=dict(name=item["name"], arguments=item["arguments"]),
            )
            # One assistant turn may emit reasoning, a message and calls as separate items.
            if messages and messages[-1]["role"] == "assistant":
                turn = messages[-1]
                turn.setdefault("tool_calls", []).append(call)
            else:
                turn = dict(role="assistant", content=None, tool_calls=[call])
                messages.append(turn)
            if pending_reasoning:
                prior = turn.get("reasoning_content")
                turn["reasoning_content"] = (
                    f"{prior}\n{pending_reasoning}" if prior else pending_reasoning
                )
                pending_reasoning = None
        elif kind == "function_call_output":
            pending_reasoning = None
            messages.append(
                dict(role="tool", tool_call_id=item["call_id"], content=text_parts(item["output"]))
            )
        else:
            raise ValueError(f"Unsupported input type: {kind}")

    reasoning = body.get("reasoning") or {}
    if not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    exclude = reasoning.get("exclude")
    if exclude is not None and type(exclude) is not bool:
        raise ValueError("reasoning.exclude must be a boolean")
    req = dict(
        model=body["model"],
        messages=messages,
        stream=body.get("stream", False),
        include_reasoning=not (exclude is True or reasoning.get("summary") == "none"),
    )
    if req["stream"]:
        req["stream_options"] = {"include_usage": True}
    tools = []
    for tool in body.get("tools") or []:
        # Clients may advertise optional hosted tools alongside local functions.
        if tool["type"] == "function":
            if not tool.get("name") or tool.get("strict"):
                raise ValueError("Expected a named function without strict schema enforcement")
            tools.append(
                dict(
                    type="function",
                    function={
                        k: tool[k] for k in ("name", "description", "parameters") if k in tool
                    },
                )
            )
    if tools:
        req["tools"] = tools
    elif body.get("tools") and body.get("tool_choice") != "none":
        raise ValueError("Only client-side function tools are supported")
    for key in ("temperature", "top_p", "tool_choice", "parallel_tool_calls"):
        if body.get(key) is not None:
            req[key] = body[key]
    if body.get("max_output_tokens") is not None:
        req["max_tokens"] = body["max_output_tokens"]
    req["reasoning_effort"] = reasoning.get("effort")
    return ChatCompletionRequest.model_validate(req)


def _response(model):
    return dict(
        id=uid("resp"),
        object="response",
        created_at=int(time.time()),
        model=model,
        status="in_progress",
        output=[],
        error=None,
        incomplete_details=None,
        usage=None,
        store=False,
    )


def _usage(u):
    return dict(
        input_tokens=u["prompt_tokens"],
        output_tokens=u["completion_tokens"],
        total_tokens=u["total_tokens"],
        input_tokens_details=u.get("prompt_tokens_details") or {"cached_tokens": 0},
        output_tokens_details=u.get("completion_tokens_details") or {"reasoning_tokens": 0},
    )


def _part(text):
    return dict(type="output_text", text=text, annotations=[], logprobs=[])


def _reasoning_text(item):
    summary = item.get("summary")
    if isinstance(summary, str):
        return summary or None
    if not isinstance(summary, list):
        return None
    texts = [
        part["text"]
        for part in summary
        if isinstance(part, dict)
        and part.get("type") in ("summary_text", "text")
        and part.get("text")
    ]
    return "\n".join(texts) or None


def _reasoning_item():
    return dict(type="reasoning", id=uid("rs"), summary=[], status="in_progress")


def _summary_part(text):
    return dict(type="summary_text", text=text)


def _message():
    return dict(type="message", id=uid("msg"), role="assistant", content=[], status="in_progress")


def _call(tc):
    function = tc.get("function") or {}
    return dict(
        type="function_call",
        id=uid("fc"),
        status="in_progress",
        call_id=tc.get("id") or uid("call"),
        name=function.get("name") or "",
        arguments="",
    )


def _finish(response, reason):
    if reason not in ("stop", "length", "tool_calls"):
        raise ValueError("Missing or unsupported finish reason")
    response["status"] = "incomplete" if reason == "length" else "completed"
    if reason == "length":
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    for item in response["output"]:
        item["status"] = response["status"]


def _completed(chat):
    response = _response(chat["model"])
    choice = chat["choices"][0]
    message = choice["message"]
    if message.get("reasoning_content"):
        item = _reasoning_item()
        item["summary"].append(_summary_part(message["reasoning_content"]))
        response["output"].append(item)
    if message.get("content"):
        item = _message()
        item["content"].append(_part(message["content"]))
        response["output"].append(item)
    for tc in message.get("tool_calls") or []:
        call = _call(tc)
        call["arguments"] = tc["function"]["arguments"]
        response["output"].append(call)
    response["usage"] = _usage(chat["usage"])
    _finish(response, choice["finish_reason"])
    return response


async def _stream(source, model):
    async with aclosing(source):
        async for event in _events(source, model):
            yield event


async def _events(source, model):
    """The pinned server yields one complete chat SSE event per chunk."""
    response = _response(model)
    seq = 0

    def event(kind, **fields):
        nonlocal seq
        name = "response." + kind
        data = dict(type=name, sequence_number=seq, **fields)
        seq += 1
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    yield event("created", response=response)
    yield event("in_progress", response=response)
    output = response["output"]
    msg = None
    reasoning = None
    reasoning_pos = None
    summary = None
    calls = {}
    finish = None
    try:
        async for line in source:
            if line.startswith(":"):
                yield line
                continue
            payload = line.removeprefix("data:").strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                response.update(status="failed", error=chunk["error"])
                yield event("failed", response=response)
                return
            if chunk.get("usage"):
                response["usage"] = _usage(chunk["usage"])
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                thought = delta.get("reasoning_content")
                if thought:
                    if reasoning is None:
                        reasoning = _reasoning_item()
                        reasoning_pos = len(output)
                        output.append(reasoning)
                        yield event("output_item.added", output_index=reasoning_pos, item=reasoning)
                        summary = _summary_part("")
                        reasoning["summary"].append(summary)
                        yield event(
                            "reasoning_summary_part.added",
                            output_index=reasoning_pos,
                            item_id=reasoning["id"],
                            summary_index=0,
                            part=summary,
                        )
                    summary["text"] += thought
                    yield event(
                        "reasoning_summary_text.delta",
                        output_index=reasoning_pos,
                        item_id=reasoning["id"],
                        summary_index=0,
                        delta=thought,
                    )
                text = delta.get("content")
                if text:
                    if msg is None:
                        msg = _message()
                        pos = len(output)
                        output.append(msg)
                        yield event("output_item.added", output_index=pos, item=msg)
                        part = _part("")
                        msg["content"].append(part)
                        ref = dict(output_index=pos, item_id=msg["id"], content_index=0)
                        yield event("content_part.added", part=part, **ref)
                    part["text"] += text
                    yield event("output_text.delta", delta=text, logprobs=[], **ref)
                for tc in delta.get("tool_calls", []):
                    idx = tc.get("index", 0)
                    if idx not in calls:
                        call = _call(tc)
                        calls[idx] = (len(output), call)
                        output.append(call)
                        yield event("output_item.added", output_index=len(output) - 1, item=call)
                    n, call = calls[idx]
                    args = tc["function"].get("arguments")
                    if args:
                        call["arguments"] += args
                        yield event(
                            "function_call_arguments.delta",
                            output_index=n,
                            item_id=call["id"],
                            delta=args,
                        )
        _finish(response, finish)
        for i, item in enumerate(output):
            if reasoning is not None and item is reasoning:
                yield event(
                    "reasoning_summary_text.done",
                    text=summary["text"],
                    output_index=i,
                    item_id=item["id"],
                    summary_index=0,
                )
                yield event(
                    "reasoning_summary_part.done",
                    part=summary,
                    output_index=i,
                    item_id=item["id"],
                    summary_index=0,
                )
            elif item is msg:
                yield event("output_text.done", text=part["text"], logprobs=[], **ref)
                yield event("content_part.done", part=part, **ref)
            else:
                yield event(
                    "function_call_arguments.done",
                    item_id=item["id"],
                    name=item["name"],
                    arguments=item["arguments"],
                    output_index=i,
                )
            yield event("output_item.done", output_index=i, item=item)
        yield event(response["status"], response=response)
    except (ValueError, KeyError, TypeError):
        response.update(
            status="failed", error=dict(code="server_error", message="Invalid chat stream")
        )
        yield event("failed", response=response)
