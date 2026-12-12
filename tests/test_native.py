"""Serve .ptn models through the native worker backend."""
import platform

import pytest
from muse_inference import glimmer, runtime
from muse_inference.config import load_settings


def flag(options, name):
    return options[options.index(name) + 1]


def test_resolves_a_ptn_file_or_a_directory_holding_one(tmp_path):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    assert runtime.resolve_model(model) == model
    assert runtime.resolve_model(tmp_path) == model
    (tmp_path / "glimmer.pte").write_bytes(b"pte")
    with pytest.raises(ValueError, match="Multiple models"):
        runtime.resolve_model(tmp_path)


def test_ptn_runs_native_without_pte_companions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    model = tmp_path / "glimmer.ptn"
    (tmp_path / "pos_embed.bin").write_bytes(b"pos")
    options = glimmer.server_options(model, load_settings({"dflash": True}))
    assert flag(options, "--backend") == "native"
    assert flag(options, "--model-path") == str(model)
    assert flag(options, "--native-device") == "gpu"
    for absent in ("--data-path", "--pos-embed-path", "--dflash", "--native-kv-dtype"):
        assert absent not in options
    assert "DFlash is not available for .ptn models yet" in capsys.readouterr().err


def test_cpu_keeps_the_worker_kv_default(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: False)
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({}))
    assert flag(options, "--native-device") == "cpu"
    assert "--native-kv-dtype" not in options


def test_explicit_device_overrides_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    options = glimmer.server_options(
        tmp_path / "glimmer.ptn", load_settings({"native_device": "cpu"})
    )
    assert flag(options, "--native-device") == "cpu"


def test_pte_keeps_its_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({}))
    assert flag(options, "--backend") == "mlx"
    assert "--native-device" not in options


@pytest.fixture
def drivers(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)

    def install(vendor):
        driver = tmp_path / vendor
        driver.write_text("driver")
        monkeypatch.setattr(glimmer, "NVIDIA_DRIVER" if vendor == "nvidia" else "AMD_DRIVER", driver)

    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    monkeypatch.setattr(glimmer, "AMD_DRIVER", tmp_path / "no-kfd")
    return install


@pytest.mark.parametrize(("vendor", "variable", "value", "device"), [
    ("amd", None, None, "gpu"),
    ("amd", "ROCR_VISIBLE_DEVICES", "", "cpu"),
    ("amd", "HIP_VISIBLE_DEVICES", "-1", "cpu"),
    ("amd", "CUDA_VISIBLE_DEVICES", "", "cpu"),
    ("amd", "ROCR_VISIBLE_DEVICES", "0", "gpu"),
    ("nvidia", None, None, "gpu"),
    ("nvidia", "CUDA_VISIBLE_DEVICES", "", "cpu"),
    ("nvidia", "ROCR_VISIBLE_DEVICES", "", "gpu"),
    (None, None, None, "cpu"),
])
def test_auto_honors_hidden_gpus(tmp_path, monkeypatch, capsys, drivers, vendor, variable, value, device):
    if vendor:
        drivers(vendor)
    if variable:
        monkeypatch.setenv(variable, value)
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({"native_device": "auto"}))
    assert flag(options, "--native-device") == device
    hidden = vendor is not None and device == "cpu"
    assert ("hide every GPU; serving on the CPU" in capsys.readouterr().err) is hidden


def fake_launcher(monkeypatch, usage):
    import sys
    import types

    def parse(argv):
        print(usage)
        raise SystemExit(0)

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("usage", "supported"), [
    ("usage: serve_batching.py [--backend {mlx,cuda,native}] [--native-device {cpu,gpu}]", True),
    ("usage: serve_batching.py [--backend {mlx,cuda}]", False),
    ("", False),
])
def test_ptn_serving_needs_a_native_launcher(tmp_path, monkeypatch, usage, supported):
    fake_launcher(monkeypatch, usage)
    try:
        assert glimmer.native_serving_supported() is supported
        if not supported:
            with pytest.raises(ValueError, match="cannot serve .ptn models"):
                glimmer.build_app(tmp_path / "glimmer.ptn", load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize("colored", [False, True], ids=["plain", "colored"])
def test_launcher_help_is_read_without_color(monkeypatch, colored):
    import os
    import sys

    usage = "usage: serve_batching.py [--backend {mlx,cuda,native}]"
    if colored:
        usage = "usage: serve_batching.py [\x1b[1;36m--backend\x1b[0m {\x1b[33mmlx,cuda,native\x1b[0m}]"
    seen = {}

    def parse(argv):
        seen.update((name, os.environ.get(name)) for name in ("NO_COLOR", "PYTHON_COLORS"))
        print(usage)
        raise SystemExit(0)

    fake_launcher(monkeypatch, usage)
    monkeypatch.setattr(sys.modules["muse_inference._vendor.glimmer.serve_batching"], "_parse_args", parse)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "1")
    try:
        assert glimmer.native_serving_supported() is True
        assert seen == {"NO_COLOR": "1", "PYTHON_COLORS": "0"}
        assert "NO_COLOR" not in os.environ and os.environ["PYTHON_COLORS"] == "1"
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("args", "dflash"), [([], False), (["--dflash"], True), (["--no-dflash"], False)])
def test_ptn_ignores_the_platform_dflash_default(tmp_path, monkeypatch, args, dflash):
    from unittest.mock import Mock

    from muse_inference.cli import main

    # The Metal default turns DFlash on; it describes a .pte, which carries its own draft.
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), *args]) == 0
    assert serve.call_args.args[1].dflash is dflash
