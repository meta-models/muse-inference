# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from muse_inference import Client


def test_generate_sends_independent_prompts(monkeypatch):
    requests = []

    def post(url, **kwargs):
        requests.append((url, kwargs))
        message = {"reasoning_content": "thinking", "content": "Hello!"}
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"choices": [{"message": message}]}
        )

    monkeypatch.setattr(httpx, "post", post)
    client = Client()
    assert client.generate("First", system="Be brief.", temperature=0, max_tokens=64) == "Hello!"
    assert client.generate("Second") == "Hello!"
    url, kwargs = requests[0]
    assert url == "http://127.0.0.1:8000/v1/chat/completions"
    assert kwargs["json"] == {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "First"},
        ],
        "temperature": 0,
        "max_tokens": 64,
    }
    assert requests[1][1]["json"] == {
        "messages": [{"role": "user", "content": "Second"}],
    }


@pytest.mark.parametrize("magic,mime", [(b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg")])
def test_generate_sends_image_before_question(tmp_path, monkeypatch, magic, mime):
    import base64

    image = magic + b"fixture"
    path = tmp_path / "no-extension"
    path.write_bytes(image)
    part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode()}"}}
    assert Client.image_part(image) == Client.image_part(str(path)) == part
    client = Client()

    def chat(messages, **options):
        assert messages == [
            {"role": "system", "content": "Describe the photo."},
            {"role": "user", "content": [part, {"type": "text", "text": "What color?"}]},
        ]
        assert options == {"temperature": 0, "max_tokens": 64}
        return {"choices": [{"message": {"content": "Blue"}}]}

    monkeypatch.setattr(client, "chat", chat)
    assert client.generate("What color?", image=path, system="Describe the photo.", temperature=0, max_tokens=64) == "Blue"


def test_image_part_rejects_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="local JPEG or PNG"):
        Client.image_part(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="JPEG or PNG image data"):
        Client.image_part(b"GIF89a")
    large = tmp_path / "large.jpg"
    with large.open("wb") as source:
        source.truncate(20 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="20 MiB"):
        Client.image_part(large)


def test_generate_sends_video_with_image_before_question(tmp_path, monkeypatch):
    import base64

    video = b"\x00\x00\x00\x10ftypisom\x00\x00\x00\x00"
    path = tmp_path / "clip.mp4"
    path.write_bytes(video)
    data_url = "data:video/mp4;base64," + base64.b64encode(video).decode()
    part = {"type": "video_url", "video_url": {"url": data_url}}
    assert Client.video_part(video) == Client.video_part(path) == part
    image = b"\x89PNG\r\n\x1a\nfixture"
    client = Client()

    def chat(messages, **options):
        assert messages == [
            {
                "role": "user",
                "content": [Client.image_part(image), part, {"type": "text", "text": "Compare."}],
            }
        ]
        return {"choices": [{"message": {"content": "Both show a dog."}}]}

    monkeypatch.setattr(client, "chat", chat)
    assert client.generate("Compare.", image=image, video=path) == "Both show a dog."


def test_video_part_rejects_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="local MP4"):
        Client.video_part(tmp_path / "missing.mp4")
    with pytest.raises(ValueError, match="MP4 video data"):
        Client.video_part(b"GIF89a")
    large = tmp_path / "large.mp4"
    with large.open("wb") as source:
        source.truncate(20 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="20 MiB"):
        Client.video_part(large)


@pytest.mark.parametrize("body, visible", [
    ({"error": {"message": "Video exceeds the resized-pixel limit. Trim or split the clip.",
                "code": "invalid_argument"}}, "Trim or split the clip."),
    ({"error": {"message": "Video exceeds the source-decode limit. Reduce frame rate.",
                "code": "invalid_argument"}}, "Reduce frame rate."),
    ({"error": {"message": "The 20 MiB limit applies across all media attachments.",
                "code": "invalid_argument"}}, "across all media attachments"),
    ({"error": {"message": "4096 token maximum. The request needs 4250 tokens.",
                "code": "context_length_exceeded"}}, "4250 tokens"),
    ({"error": {"message": "Invalid MP4."}}, "Invalid MP4."),
    ({"error": "unknown error format"}, "400 Bad Request"),
    (None, "400 Bad Request"),
])
def test_http_error_shows_server_message_and_preserves_response(monkeypatch, body, visible):
    request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
    response = httpx.Response(400, request=request, **(
        {"json": body} if body is not None else {"text": "non-JSON error"}
    ))
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)

    with pytest.raises(httpx.HTTPStatusError) as failure:
        Client().generate("Describe the clip.", video=b"\x00\x00\x00\x0cftypisom")
    assert visible in str(failure.value)
    assert failure.value.request is request
    assert failure.value.response is response
    assert failure.value.response.status_code == 400


def test_generate_returns_empty_string_for_reasoning_only_reply(monkeypatch):
    message = {"role": "assistant", "reasoning_content": "Let me think..."}
    reply = {"choices": [{"message": message, "finish_reason": "length"}]}
    client = Client()
    monkeypatch.setattr(client, "chat", lambda messages, **options: reply)

    assert client.generate("Hi", max_tokens=1) == ""


def test_chat_preserves_request_options_and_full_response(monkeypatch):
    messages = [{"role": "user", "content": "Hello"}]
    completion = {"choices": [{"message": {"content": "Hi"}}], "usage": {"total_tokens": 16}}

    def post(url, *, json, timeout, trust_env, headers):
        assert url == "http://localhost:8001/v1/chat/completions"
        assert json == {"model": "custom", "messages": messages, "tools": []}
        assert timeout == 42
        return httpx.Response(200, request=httpx.Request("POST", url), json=completion)

    monkeypatch.setattr(httpx, "post", post)
    client = Client(base_url="http://localhost:8001/v1/", model="custom", timeout=42)
    assert client.chat(messages, tools=[]) == completion
    with pytest.raises(ValueError, match="stream=False"):
        client.chat(messages, stream=True)


def test_connection_error_includes_startup_command(monkeypatch):
    def post(url, **kwargs):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(httpx.ConnectError, match="muse-inference serve"):
        Client().generate("Hello")


def test_request_timing_is_opt_in_and_goes_to_stderr(monkeypatch, capsys):
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost"),
        json={"choices": [{"message": {"content": "ok"}}]},
    )
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)
    assert Client().generate("Hi") == "ok"
    assert capsys.readouterr().err == ""
    assert Client(timings=True).generate("Hi") == "ok"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "server timings unavailable\n"


def test_chat_reports_server_measurements(monkeypatch, capsys):
    def post(url, *, headers, **kwargs):
        assert headers == {"x-muse-inference-timings": "1"}
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={},
            headers={"x-muse-inference-timings": '{"ttft_ms":180,"decode_tok_s":42}'},
        )

    monkeypatch.setattr(httpx, "post", post)
    assert Client(timings=True).chat([])["timings"] == {"ttft_ms": 180, "decode_tok_s": 42}
    assert capsys.readouterr().err == "TTFT 180.0 ms | prefill n/a | decode 42.0 tok/s\n"


@pytest.mark.parametrize("header", [
    "{invalid json",
    "null",
    "[]",
    '{"ttft_ms": "unavailable"}',
    '{"ttft_ms": 180, "decode_tok_s": []}',
])
def test_invalid_timing_header_preserves_completion(monkeypatch, capsys, header):
    completion = {"choices": [{"message": {"content": "ok"}}]}
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost"),
        json=completion,
        headers={"x-muse-inference-timings": header},
    )
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)

    assert Client(timings=True).chat([]) == completion
    assert Client(timings=True).generate("Hi") == "ok"
    assert capsys.readouterr().err == "server timings unavailable\n" * 2
