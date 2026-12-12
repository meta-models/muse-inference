"""Serve .ptn models through the native worker backend."""
import os
import platform
from unittest.mock import Mock

import pytest
from muse_inference import glimmer, runtime
from muse_inference.cli import main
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
    assert "DFlash needs dflash.ptn or dflash2.ptn next to glimmer.ptn" in capsys.readouterr().err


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
def ptn_with_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    return model


@pytest.mark.parametrize(
    ("drafts", "chosen"),
    [(["dflash.ptn"], "dflash.ptn"), (["dflash2.ptn"], "dflash2.ptn"), (["dflash2.ptn", "dflash.ptn"], "dflash.ptn")],
)
def test_gpu_dflash_passes_the_draft_next_to_the_model(ptn_with_draft, monkeypatch, capsys, drafts, chosen):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    for name in drafts:
        (ptn_with_draft.parent / name).write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_n_draft": 0}))
    assert "--dflash" in options
    assert flag(options, "--dflash-n-draft") == "0"
    assert flag(options, "--dflash-draft") == str(ptn_with_draft.parent / chosen)
    assert "--dflash-on-cpu" not in options
    assert flag(options, "--native-device") == "gpu"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dflash": True}, "DFlash needs dflash.ptn or dflash2.ptn next to glimmer.ptn, or --dflash-draft; serving without it."),
        ({"dflash": True, "native_device": "cpu"}, "DFlash is off on the CPU"),
    ],
)
def test_dflash_falls_back_to_plain_decoding_with_one_line(ptn_with_draft, monkeypatch, capsys, overrides, message):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    if overrides.get("native_device") == "cpu":
        (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings(overrides))
    for absent in ("--dflash", "--dflash-draft", "--dflash-on-cpu"):
        assert absent not in options
    error = capsys.readouterr().err
    assert message in error and error.count("\n") == 1


def test_cpu_dflash_is_an_explicit_opt_in(ptn_with_draft, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: False)
    (ptn_with_draft.parent / "dflash2.ptn").write_bytes(b"draft")
    options = glimmer.server_options(
        ptn_with_draft, load_settings({"dflash": True, "native_dflash_on_cpu": True})
    )
    assert flag(options, "--native-device") == "cpu"
    assert flag(options, "--dflash-draft") == str(ptn_with_draft.parent / "dflash2.ptn")
    assert "--dflash-on-cpu" in options


def test_launcher_without_ptn_dflash_serves_without_it(ptn_with_draft, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: False)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True}))
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert "cannot run DFlash with .ptn models; serving without it." in capsys.readouterr().err


def test_dflash_off_ignores_a_present_draft(ptn_with_draft, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": False}))
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert capsys.readouterr().err == ""


def test_capability_reads_the_packaged_launcher_help(monkeypatch):
    import sys
    import types

    def install(flags):
        def parse(argv):
            assert argv == ["--help"]
            print("usage: serve_batching " + " ".join(flags))
            raise SystemExit(0)

        vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
        launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
        launcher._parse_args = parse
        vendor.glimmer, muse.serve_batching = muse, launcher
        for module in (vendor, muse, launcher):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    try:
        for flags, expected in ((["--dflash", "--dflash-draft PATH"], True), (["--dflash"], False)):
            glimmer.launcher_help.cache_clear()
            install(flags)
            assert glimmer.native_dflash_supported() is expected
        glimmer.launcher_help.cache_clear()
        monkeypatch.setitem(sys.modules, "muse_inference._vendor.glimmer.serve_batching", None)
        assert glimmer.native_dflash_supported() is False
    finally:
        glimmer.launcher_help.cache_clear()


def test_drafts_are_not_models(tmp_path):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    for name in ("dflash.ptn", "dflash2.ptn"):
        (tmp_path / name).write_bytes(b"draft")
    assert runtime.resolve_model(tmp_path) == model
    with pytest.raises(ValueError, match="is a DFlash draft"):
        runtime.resolve_model(tmp_path / "dflash.ptn")


def test_pte_dflash_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    (tmp_path / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({"dflash": True, "dflash_n_draft": 7}))
    assert flag(options, "--backend") == "mlx"
    assert flag(options, "--dflash-n-draft") == "7"
    for absent in ("--dflash-draft", "--dflash-on-cpu", "--native-device"):
        assert absent not in options


@pytest.mark.parametrize("companion", [True, False])
def test_explicit_draft_overrides_the_companion_lookup(ptn_with_draft, tmp_path, monkeypatch, capsys, companion):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    if companion:
        (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    chosen = tmp_path / "drafts" / "other-dflash2.ptn"
    chosen.parent.mkdir()
    chosen.write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(chosen)}))
    assert flag(options, "--dflash-draft") == str(chosen)
    assert capsys.readouterr().err == ""


def test_missing_explicit_draft_is_refused(ptn_with_draft, tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    missing = tmp_path / "missing.ptn"
    with pytest.raises(ValueError, match=f"DFlash draft not found: {missing}"):
        glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(missing)}))


def test_explicit_draft_is_unused_with_dflash_off(ptn_with_draft, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    settings = load_settings({"dflash": False, "dflash_draft": str(tmp_path / "missing.ptn")})
    options = glimmer.server_options(ptn_with_draft, settings)
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert capsys.readouterr().err == ""


def test_explicit_draft_is_refused_for_a_pte(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    draft = tmp_path / "dflash.ptn"
    draft.write_bytes(b"draft")
    with pytest.raises(ValueError, match="--dflash-draft is for .ptn models"):
        glimmer.server_options(tmp_path / "model.pte", load_settings({"dflash": True, "dflash_draft": str(draft)}))


@pytest.mark.parametrize(("extra", "dflash"), [([], True), (["--no-dflash"], False), (["--dflash"], True)])
def test_cli_draft_turns_dflash_on_unless_disabled(tmp_path, monkeypatch, extra, dflash):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    draft = tmp_path / "draft.ptn"
    draft.write_bytes(b"draft")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--dflash-draft", str(draft), *extra]) == 0
    settings = serve.call_args.args[1]
    assert settings.dflash is dflash and settings.dflash_draft == str(draft)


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


@pytest.mark.parametrize(("args", "draft", "dflash"), [
    ([], False, False), ([], True, True), (["--dflash"], False, True), (["--no-dflash"], True, False),
])
def test_ptn_uses_the_platform_dflash_default_only_with_a_draft(tmp_path, monkeypatch, args, draft, dflash):
    # The Metal default turns DFlash on; it describes a .pte, which carries its own draft.
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    if draft:
        (tmp_path / "dflash.ptn").write_bytes(b"draft")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), *args]) == 0
    assert serve.call_args.args[1].dflash is dflash


def test_an_explicit_draft_must_be_a_ptn(ptn_with_draft, tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    draft = tmp_path / "dflash.pte"
    draft.write_bytes(b"draft")
    with pytest.raises(ValueError, match="A DFlash draft is a .ptn package"):
        glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(draft)}))


@pytest.fixture
def rocm(tmp_path, monkeypatch):
    def library(root, name=glimmer.ROCM_RUNTIME):
        path = tmp_path / root
        path.mkdir(parents=True, exist_ok=True)
        if name:
            (path / name).write_bytes(b"elf")
        return path

    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.setattr(glimmer, "_site_packages", lambda: [tmp_path / "site"])
    monkeypatch.setattr(glimmer, "DEFAULT_ROCM", tmp_path / "opt-rocm")
    return library


def test_runtime_wheels_in_this_environment_go_first(rocm, monkeypatch, capsys):
    core = rocm("site/_rocm_sdk_core/lib")
    libraries = rocm("site/_rocm_sdk_libraries/lib", name=None)
    monkeypatch.setenv("ROCM_PATH", str(rocm("system/lib").parent))
    glimmer.use_rocm_runtime()
    assert glimmer.os.environ["LD_LIBRARY_PATH"] == f"{core}:{libraries}:/existing/lib"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


@pytest.mark.parametrize("variable", [True, False])
def test_system_rocm_is_used_without_the_runtime_wheels(rocm, monkeypatch, variable):
    if variable:
        system = rocm("system/lib")
        monkeypatch.setenv("ROCM_PATH", str(system.parent))
        monkeypatch.setattr(glimmer, "DEFAULT_ROCM", system.parent.parent / "absent")
    else:
        system = rocm("opt-rocm/lib")
        monkeypatch.setenv("ROCM_PATH", str(rocm("without-runtime/lib", name=None).parent))
    glimmer.use_rocm_runtime()
    assert glimmer.os.environ["LD_LIBRARY_PATH"] == f"{system}:/existing/lib"


def test_an_older_rocm_is_left_alone(rocm, capsys):
    rocm("opt-rocm/lib", name="libamdhip64.so.6")
    glimmer.use_rocm_runtime()
    assert glimmer.os.environ["LD_LIBRARY_PATH"] == "/existing/lib"
    assert capsys.readouterr().err == ""


def test_runtime_already_on_the_loader_path_is_not_added_twice(rocm, monkeypatch, capsys):
    core = rocm("site/_rocm_sdk_core/lib")
    libraries = rocm("site/_rocm_sdk_libraries/lib", name=None)
    monkeypatch.setenv("LD_LIBRARY_PATH", f"/existing/lib:{libraries}:{core}")
    glimmer.use_rocm_runtime()
    assert glimmer.os.environ["LD_LIBRARY_PATH"] == f"/existing/lib:{libraries}:{core}"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("name", "system", "called"), [("glimmer.ptn", "Linux", True), ("model.pte", "Linux", False), ("glimmer.ptn", "Darwin", False)])
def test_only_linux_ptn_serving_looks_for_rocm(tmp_path, monkeypatch, name, system, called):
    import sys
    import types

    class Stop(Exception):
        pass

    def parse(argv):
        raise Stop

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer.platform, "system", lambda: system)
    monkeypatch.setattr(glimmer, "server_options", lambda model, settings: [])
    monkeypatch.setattr(glimmer, "native_serving_supported", lambda: True)
    order = []
    runtime_lookup = Mock(side_effect=lambda: order.append("runtime"))
    device_choice = Mock(side_effect=lambda settings: order.append("probe") or settings)
    monkeypatch.setattr(glimmer, "use_rocm_runtime", runtime_lookup)
    monkeypatch.setattr(glimmer, "resolve_native_device", device_choice)
    with pytest.raises(Stop):
        glimmer.build_app(tmp_path / name, load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    # The probe only sees a ROCm GPU once the runtime is on the library path.
    assert order == (["runtime", "probe"] if called else [])

@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_the_launcher_gets_the_device_the_report_chose(tmp_path, monkeypatch, device):
    import sys
    import types

    class Stop(Exception):
        pass

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = lambda argv: None
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "native_serving_supported", lambda: True)
    monkeypatch.setattr(glimmer, "use_rocm_runtime", lambda: None)
    monkeypatch.setattr(glimmer, "resolve_native_device", lambda settings: settings.model_copy(update={"native_device": device}))
    seen = []

    def options(model, settings):
        seen.append(settings.native_device)
        raise Stop

    monkeypatch.setattr(glimmer, "server_options", options)
    with pytest.raises(Stop):
        glimmer.build_app(tmp_path / "glimmer.ptn", load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    assert seen == [device]


@pytest.fixture(autouse=True)
def no_amd_gpus(tmp_path, monkeypatch):
    # Tests choose the host's GPUs; the machine running them never decides.
    monkeypatch.setattr(glimmer, "KFD_TOPOLOGY", tmp_path / "no-kfd")


def device_report(devices, issues=(), returncode=0):
    import json
    import subprocess

    report = {"schema": 1, "dynamic": True, "backend_dir": "native", "log": "",
              "devices": [{"type": kind, "id": name} for kind, name in devices],
              "issues": [{"module": module, "reason": reason} for module, reason in issues]}
    return subprocess.CompletedProcess([], returncode, stdout="loading\n" + json.dumps(report) + "\n", stderr="")


HIP_MISSING = ("libggml-hip.so", "libamdhip64.so.7: cannot open shared object file: No such file or directory")


@pytest.mark.parametrize(("requested", "devices", "chosen"), [
    ("auto", [("cpu", "cpu"), ("gpu", "rocm:0")], "gpu"),
    ("gpu", [("cpu", "cpu"), ("gpu", "rocm:0")], "gpu"),
    ("auto", [("cpu", "cpu")], "cpu"),
])
def test_the_worker_report_chooses_the_device(monkeypatch, capsys, requested, devices, chosen):
    issues = [] if chosen == "gpu" else [HIP_MISSING]
    monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: device_report(devices, issues))
    settings = glimmer.resolve_native_device(load_settings({"native_device": requested}))
    assert settings.native_device == chosen
    err = capsys.readouterr().err
    if chosen == "cpu":
        assert "no GPU for the native worker (libggml-hip.so: libamdhip64.so.7: cannot open" in err
        assert "serving on the CPU" in err
    else:
        assert err == ""


@pytest.mark.parametrize(("requested", "devices", "returncode", "error"), [
    ("gpu", [("cpu", "cpu")], 0, "found no GPU: libggml-hip.so: libamdhip64.so.7"),
    ("auto", [], 1, "found no usable device: libggml-hip.so"),
])
def test_a_missing_device_is_refused_with_the_reasons(monkeypatch, requested, devices, returncode, error):
    monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: device_report(devices, [HIP_MISSING], returncode))
    with pytest.raises(ValueError, match=error):
        glimmer.resolve_native_device(load_settings({"native_device": requested}))


@pytest.mark.parametrize("result", ["old worker", "not json", "schema 2", "missing worker"])
def test_a_worker_without_a_report_keeps_the_requested_device(monkeypatch, result):
    import json
    import subprocess

    def run(*args, **kwargs):
        if result == "missing worker":
            raise FileNotFoundError(args[0][0])
        stdout = {"old worker": "", "not json": "{not json\n", "schema 2": json.dumps({"schema": 2, "devices": []}) + "\n"}[result]
        return subprocess.CompletedProcess([], 1, stdout=stdout, stderr="ERROR: unknown command line flag 'native_list_devices'")

    monkeypatch.setattr(glimmer.subprocess, "run", run)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "auto"


def test_cpu_serving_never_probes_the_worker(monkeypatch):
    probe = Mock()
    monkeypatch.setattr(glimmer.subprocess, "run", probe)
    assert glimmer.resolve_native_device(load_settings({"native_device": "cpu"})).native_device == "cpu"
    assert not probe.called


def test_the_probe_runs_the_packaged_worker_alone(monkeypatch):
    calls = []
    monkeypatch.setattr(glimmer.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs)) or device_report([("cpu", "cpu")]))
    glimmer.native_report(glimmer.native_dir() / "muse_glimmer_batching_worker")
    (argv, kwargs), = calls
    assert argv[1:] == ["--backend=native", "--native_list_devices"]
    assert kwargs["stdin"] is glimmer.subprocess.DEVNULL and kwargs["timeout"] > 0



@pytest.fixture
def amd_host(tmp_path, monkeypatch):
    """A host with the given GPUs, serving with AMD's runtime wheels or a system ROCm."""
    def make(versions, kernels=(), runtime="wheels"):
        nodes = tmp_path / "kfd"
        for index, version in enumerate([0, *versions]):  # node 0 is the CPU
            (nodes / str(index)).mkdir(parents=True)
            (nodes / str(index) / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\nunique_id {index}\n")
        site = tmp_path / "site"
        libraries = site / ("_rocm_sdk_libraries/lib" if runtime == "wheels" else "opt-rocm/lib")
        for name in kernels:
            (libraries / "rocblas/library" / name).parent.mkdir(parents=True, exist_ok=True)
            (libraries / "rocblas/library" / name).write_bytes(b"kernels")
        dirs = [site / "_rocm_sdk_core/lib", libraries] if runtime == "wheels" else [libraries]
        monkeypatch.setattr(glimmer, "KFD_TOPOLOGY", nodes)
        monkeypatch.setattr(glimmer, "rocm_library_dirs", lambda: dirs)
        monkeypatch.setattr(glimmer.metadata, "version", lambda name: "10.0.0")
        monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: device_report([("cpu", "cpu"), ("gpu", "rocm:0")]))

    return make


def test_architecture_names_come_from_kfd_topology(amd_host):
    amd_host([90402, 90500, 90010, 110000, 90402])
    assert glimmer.gpu_architectures() == {"gfx942", "gfx950", "gfx90a", "gfx1100"}


@pytest.mark.parametrize(("versions", "kernels"), [
    ([90402], ["gfx942/TensileLibrary_Type_HH_Contraction_gfx942.dat"]),
    ([110000], ["TensileLibrary_Type_HH_Contraction_gfx1100.dat"]),
    ([90402, 110000], ["gfx942/Kernels.so-000-gfx942.hsaco", "Kernels.so-000-gfx1100.hsaco"]),
], ids=["per-arch folder", "named files", "both"])
def test_gpus_with_rocblas_kernels_serve_on_the_gpu(amd_host, capsys, versions, kernels):
    amd_host(versions, kernels)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("versions", "kernels", "missing"), [
    ([90500], [], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([90500], ["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([90402, 90500], ["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([90402, 110000], [], "gfx1100, gfx942; install rocm-sdk-device-gfx1100==10.0.0 and rocm-sdk-device-gfx942==10.0.0"),
], ids=["none installed", "wrong architecture", "one of two", "both missing"])
def test_missing_rocblas_kernels_fall_back_to_the_cpu_or_refuse(amd_host, capsys, versions, kernels, missing):
    amd_host(versions, kernels)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "cpu"
    err = capsys.readouterr().err
    assert f"no GPU for the native worker (the ROCm runtime has no rocBLAS kernels for {missing} from AMD's package index)" in err
    assert "serving on the CPU" in err
    with pytest.raises(ValueError, match=f"cannot use the GPU: the ROCm runtime has no rocBLAS kernels for {missing}"):
        glimmer.resolve_native_device(load_settings({"native_device": "gpu"}))


@pytest.mark.parametrize("case", ["system rocm", "unreadable topology"])
def test_kernel_check_applies_only_to_the_runtime_wheels_on_a_readable_host(amd_host, tmp_path, monkeypatch, case):
    amd_host([90500], runtime="system" if case == "system rocm" else "wheels")
    if case == "unreadable topology":
        monkeypatch.setattr(glimmer, "KFD_TOPOLOGY", tmp_path / "no-kfd")
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files with mode 000")
@pytest.mark.parametrize(("kernels", "chosen"), [
    (["gfx942/Kernels.so-000-gfx942.hsaco"], "gpu"),
    ([], "cpu"),
], ids=["readable gpu has kernels", "readable gpu lacks kernels"])
def test_unreadable_topology_nodes_are_skipped(amd_host, tmp_path, capsys, kernels, chosen):
    # In a container, the nodes of GPUs not assigned to the job refuse reads (EPERM).
    amd_host([90402, 90500], kernels)
    (tmp_path / "kfd/2/properties").chmod(0)
    assert glimmer.gpu_architectures() == {"gfx942"}
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == chosen
    if chosen == "cpu":
        assert "no rocBLAS kernels for gfx942; install rocm-sdk-device-gfx942==10.0.0" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files with mode 000")
def test_no_readable_topology_node_skips_the_check(amd_host, tmp_path):
    amd_host([90402, 90500])
    for node in (tmp_path / "kfd").glob("*/properties"):
        node.chmod(0)
    assert glimmer.gpu_architectures() == set()
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"
