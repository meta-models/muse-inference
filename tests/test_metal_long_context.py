# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Live regression for #101. Run against an installed Metal wheel with
MUSE_INFERENCE_METAL_LONG_CONTEXT_MODEL pointing to the Glimmer 1.5 metal-int4-text export.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from muse_inference import download, glimmer
from muse_inference.config import load_settings
from muse_inference.runtime import resolve_model


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the Metal worker")
@pytest.mark.parametrize("profile", ["eight_sessions", "catalog_default"])
def test_long_context_kv_capacity_is_per_session(monkeypatch, profile):
    path = os.environ.get("MUSE_INFERENCE_METAL_LONG_CONTEXT_MODEL")
    if not path:
        pytest.skip("set MUSE_INFERENCE_METAL_LONG_CONTEXT_MODEL to a local Glimmer 1.5 Metal export")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model = resolve_model(Path(path))
    assert model.suffix == ".pte"
    # One history fits the 4 GiB guard; sizing it for all sessions and prefix captures does not.
    if profile == "catalog_default":
        source = download._model_source("glimmer_1_5")
        settings = load_settings({}, model_defaults=source.model_dump(include={"context", "dflash"}, exclude_none=True))
        assert settings.context == 1_048_576
    else:
        settings = load_settings({
            "context": 917504,
            "concurrency": 8,
            "prefix_cache_entries": 1,
            "kv_storage": "q4_gs32_zpf16",
        })
    app = glimmer.build_app(model, settings, api_dialect="openai", evict_idle_sessions=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").json()["data"][0]["context_length"] == settings.context
        start = Barrier(settings.concurrency, timeout=30)

        def complete(index):
            start.wait()
            response = client.post("/v1/chat/completions", json={
                "model": settings.model_id,
                "session_id": f"long-context-{index}",
                "messages": [{"role": "user", "content": f"Count from {index}."}],
                "max_tokens": 1,
                "temperature": 0,
            })
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["choices"][0]["finish_reason"] == "length"
            assert result["usage"]["completion_tokens"] == 1

        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            list(pool.map(complete, range(settings.concurrency)))
