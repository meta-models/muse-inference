# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serve local ExecuTorch CUDA programs with one switch for all Helion kernels."""

import os
import platform

import pytest
from muse_inference import cli, glimmer, runtime


@pytest.mark.parametrize(("config", "flag", "expected"), [
    (None, None, "1"),
    (False, None, "0"),
    (True, "--no-helion-kernels", "0"),
    (False, "--helion-kernels", "1"),
])
def test_serve_cuda_prefill_kernels(tmp_path, monkeypatch, config, flag, expected):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("ET_CUDA_ENABLE_HELION_ATTENTION", "inherited")
    model = tmp_path / "model.pte"
    model.touch()
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    args = ["serve", "--model", str(model if flag else tmp_path)]
    if config is not None:
        path = tmp_path / "serve.toml"
        path.write_text(
            "[backends.metal]\nhelion_attention = false\n"
            f"[backends.cuda]\nhelion_kernels = {str(config).lower()}\n"
        )
        args += ["--config", str(path)]
    if flag:
        args.append(flag)

    workers = []

    def serve(path, settings, **_):
        assert path == model
        options = glimmer.server_options(path, settings)
        assert options[options.index("--backend") + 1] == "cuda"
        assert options[options.index("--data-path") + 1] == str(data)
        workers.append(glimmer.worker_environment(settings))

    monkeypatch.setattr(runtime, "serve", serve)
    assert cli.main(args) == 0
    assert workers[0]["ET_CUDA_ENABLE_HELION_ATTENTION"] == expected
    assert os.environ["ET_CUDA_ENABLE_HELION_ATTENTION"] == "inherited"


@pytest.mark.parametrize("legacy", ["--no-helion-attention", "--helion-attention", "[backends.cuda]\nhelion_attention = false"])
def test_cuda_rejects_mac_attention_setting(tmp_path, monkeypatch, capsys, legacy):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "model.pte"
    model.touch()
    if legacy.startswith("--"):
        args = [legacy]
    else:
        path = tmp_path / "serve.toml"
        path.write_text(legacy)
        args = ["--config", str(path)]
    assert cli.main(["serve", "--model", str(model), *args]) == 1
    message = capsys.readouterr().err
    assert "[backends.cuda] helion_kernels" in message and "--no-helion-kernels" in message
