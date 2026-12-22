# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Serve .ptn models through the native worker backend."""
import os
import platform
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from muse_inference import glimmer, runtime
from muse_inference.cli import main
from muse_inference.config import load_settings


def flag(options, name):
    return options[options.index(name) + 1]


def parsed_by_the_launcher(options):
    """The packaged launcher's own parse of what serve passes it."""
    import sys
    from importlib.util import find_spec

    if find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: needs the staged serving launcher")
    from muse_inference._vendor.glimmer import serve_batching

    options = list(options)
    options[options.index("--worker-bin") + 1] = sys.executable
    return serve_batching._parse_args(options)


def test_resolves_a_ptn_file_or_a_directory_holding_one(tmp_path, monkeypatch):
    from muse_inference import resources

    monkeypatch.setattr(resources, "installed_backend", lambda: None)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    assert runtime.resolve_model(model) == model
    assert runtime.resolve_model(tmp_path) == model
    (tmp_path / "glimmer.pte").write_bytes(b"pte")
    # One export per build: the CUDA and Metal builds serve the .pte; two of one format stay ambiguous.
    assert runtime.resolve_model(tmp_path) == tmp_path / "glimmer.pte"
    (tmp_path / "other.pte").write_bytes(b"pte")
    with pytest.raises(ValueError, match="Multiple models"):
        runtime.resolve_model(tmp_path)


def test_the_rocm_build_serves_the_ptn_beside_a_pte(tmp_path, monkeypatch):
    from muse_inference import resources

    monkeypatch.setattr(resources, "installed_backend", lambda: "rocm")
    for name in ("glimmer.ptn", "glimmer.pte"):
        (tmp_path / name).write_bytes(b"model")
    assert runtime.resolve_model(tmp_path) == tmp_path / "glimmer.ptn"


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


@pytest.mark.parametrize(("env", "visible"), [
    ({}, True),
    ({"ROCR_VISIBLE_DEVICES": ""}, False),
    ({"HIP_VISIBLE_DEVICES": "-1"}, False),
    ({"CUDA_VISIBLE_DEVICES": "-1"}, False),
    # HIP follows HIP_VISIBLE_DEVICES when it is set and then ignores CUDA_VISIBLE_DEVICES.
    ({"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "-1"}, True),
], ids=["none", "rocr-empty", "hip-none", "cuda-none", "hip-over-cuda"])
def test_amd_gpu_visibility_follows_the_runtime_order(tmp_path, monkeypatch, env, visible):
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    kfd = tmp_path / "kfd"
    kfd.touch()
    monkeypatch.setattr(glimmer, "AMD_DRIVER", kfd)
    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    assert glimmer.gpu_available() is visible


def test_no_gpu_without_a_driver_on_any_os(tmp_path, monkeypatch):
    # No macOS install serves a .ptn, so the Mac has no shortcut either.
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(glimmer, "AMD_DRIVER", tmp_path / "no-kfd")
    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    assert glimmer.gpu_available() is False


def test_pte_keeps_its_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({}))
    assert flag(options, "--backend") == "mlx"
    assert "--native-device" not in options


def test_a_pte_is_refused_on_the_rocm_build(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "rocm")
    with pytest.raises(ValueError, match="This ROCm build serves .ptn models only; model.pte is an export for the CUDA"):
        glimmer.server_options(tmp_path / "model.pte", load_settings({}))
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "cuda")
    (tmp_path / "aoti_cuda_blob.ptd").write_bytes(b"ptd")
    assert flag(glimmer.server_options(tmp_path / "model.pte", load_settings({})), "--backend") == "cuda"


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
    # One DFlash line; CPU serving also logs its thread count on a line of its own.
    dflash_lines = [line for line in error.splitlines() if "DFlash" in line]
    assert len(dflash_lines) == 1 and message in dflash_lines[0]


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

    native = "[--backend {mlx,cuda,native}]"
    try:
        for flags, backend, expected in (
            ([native, "--dflash", "--dflash-draft PATH"], "rocm", True),
            ([native, "--dflash"], "rocm", False),
            # Every launcher takes a draft; a worker built without the native backend cannot use it.
            ([native, "--dflash", "--dflash-draft PATH"], "cuda", False),
        ):
            glimmer.launcher_help.cache_clear()
            install(flags)
            monkeypatch.setattr(glimmer, "installed_backend", lambda backend=backend: backend)
            assert glimmer.native_dflash_supported() is expected
        glimmer.launcher_help.cache_clear()
        monkeypatch.setitem(sys.modules, "muse_inference._vendor.glimmer.serve_batching", None)
        assert glimmer.native_dflash_supported() is False
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize("stats", [False, True])
def test_dflash_stats_reach_the_launcher_only_when_asked(ptn_with_draft, monkeypatch, stats):
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    settings = load_settings({"dflash": True, "native_device": "gpu", "native_dflash_stats": stats})
    options = glimmer.server_options(ptn_with_draft, settings)
    assert ("--dflash-stats" in options) is stats
    assert parsed_by_the_launcher(options).dflash_stats is stats


def test_dflash_stats_need_dflash_to_be_on(ptn_with_draft):
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    for values in ({"dflash": False}, {"dflash": True, "native_device": "cpu"}):
        options = glimmer.server_options(ptn_with_draft, load_settings({**values, "native_dflash_stats": True}))
        # The launcher refuses --dflash-stats without --dflash.
        assert "--dflash-stats" not in options and "--dflash" not in options
        parsed_by_the_launcher(options)


@pytest.mark.parametrize("rows", [None, 0, 24])
def test_the_verify_row_cap_reaches_the_launcher_only_when_set(ptn_with_draft, rows):
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    values = {"dflash": True, "native_device": "gpu"}
    if rows is not None:
        values["native_dflash_max_verify_rows"] = rows
    options = glimmer.server_options(ptn_with_draft, load_settings(values))
    if rows is None:
        assert "--dflash-max-verify-rows" not in options
    else:
        assert flag(options, "--dflash-max-verify-rows") == str(rows)
    assert parsed_by_the_launcher(options).dflash_max_verify_rows == rows


def test_the_verify_row_cap_needs_dflash_and_a_nonnegative_count(ptn_with_draft):
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": False, "native_dflash_max_verify_rows": 24}))
    assert "--dflash-max-verify-rows" not in options
    parsed_by_the_launcher(options)
    with pytest.raises(ValueError):
        load_settings({"native_dflash_max_verify_rows": -1})


def test_serve_takes_the_verify_row_cap(tmp_path, monkeypatch):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--native-dflash-max-verify-rows", "24"]) == 0
    assert serve.call_args.args[1].native_dflash_max_verify_rows == 24
    assert main(["serve", "--model", str(model)]) == 0
    assert serve.call_args.args[1].native_dflash_max_verify_rows is None


@pytest.mark.parametrize(("threads", "passed"), [(0, None), (16, "16")])
def test_cpu_threads_reach_a_gpu_launcher_only_when_set(tmp_path, threads, passed):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    options = glimmer.server_options(model, load_settings({"native_device": "gpu", "native_cpu_threads": threads}))
    if passed is None:
        assert "--native-cpu-threads" not in options
    else:
        assert flag(options, "--native-cpu-threads") == passed
    assert parsed_by_the_launcher(options).native_cpu_threads == (int(passed) if passed else None)


@pytest.mark.parametrize(("threads", "passed"), [(0, "6"), (16, "16")])
def test_cpu_serving_defaults_to_half_the_available_cpus(tmp_path, monkeypatch, capsys, threads, passed):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    monkeypatch.setattr(glimmer, "available_cpus", lambda: 12)
    options = glimmer.server_options(model, load_settings({"native_device": "cpu", "native_cpu_threads": threads}))
    assert flag(options, "--native-cpu-threads") == passed
    assert parsed_by_the_launcher(options).native_cpu_threads == int(passed)
    # The chosen default is logged once; a count the user gave is not.
    assert ("with 6 threads, half of the 12 CPUs" in capsys.readouterr().err) == (threads == 0)


@pytest.mark.parametrize(("cpus", "expected"), [(1, 1), (2, 1), (3, 1), (7, 3), (8, 4), (384, 192)])
def test_the_default_is_half_the_cpus_and_at_least_one(monkeypatch, cpus, expected):
    monkeypatch.setattr(glimmer, "available_cpus", lambda: cpus)
    assert glimmer.default_cpu_threads()[0] == expected


def test_available_cpus_counts_the_affinity(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5, 9}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert glimmer.available_cpus() == 5


@pytest.mark.parametrize(("count", "expected"), [(12, 12), (None, 1)])
def test_available_cpus_falls_back_to_the_cpu_count_without_affinity(monkeypatch, count, expected):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: count)
    assert glimmer.available_cpus() == expected


def test_available_cpus_falls_back_when_the_affinity_cannot_be_read(monkeypatch):
    def refuse(pid):
        raise OSError("no affinity")

    monkeypatch.setattr(os, "sched_getaffinity", refuse, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert glimmer.available_cpus() == 8


@pytest.mark.parametrize("tokenizer", ["tokenizers/glimmer_1_0", "tokenizers/glimmer_1_5"])
@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_kv_storage_has_two_modes_for_ptn_models(tmp_path, monkeypatch, device, tokenizer):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    # fp16 (the default) passes nothing: the launcher keeps unquantized KV, F16 on a GPU.
    assert load_settings({}).native_kv_storage == "fp16"
    options = glimmer.server_options(model, load_settings({"native_device": device, "tokenizer": tokenizer}))
    assert "--kv-storage" not in options and "--kv-quant-impl" not in options
    q4_1 = load_settings({"native_device": device, "tokenizer": tokenizer, "native_kv_storage": "q4_1"})
    monkeypatch.setattr(glimmer, "native_kv_q4_1_supported", lambda: False)
    with pytest.raises(ValueError, match="--native-kv-storage q4_1 needs an ExecuTorch launcher.*refuses --kv-storage"):
        glimmer.server_options(model, q4_1)
    monkeypatch.setattr(glimmer, "native_kv_q4_1_supported", lambda: None)
    with pytest.raises(ValueError, match="--native-kv-storage q4_1 needs an ExecuTorch launcher.*could not be checked"):
        glimmer.server_options(model, q4_1)
    monkeypatch.setattr(glimmer, "native_kv_q4_1_supported", lambda: True)
    options = glimmer.server_options(model, q4_1)
    assert flag(options, "--kv-storage") == "q4_1"
    # Never the .pte quantizations or the emulated implementation.
    assert "--kv-quant-impl" not in options and "q4_gs32_zpf16" not in options
    with pytest.raises(ValueError):
        load_settings({"native_kv_storage": "q4_gs32_zpf16"})


@pytest.mark.parametrize("draft", [None, "dflash2.ptn"])
def test_kv_storage_on_a_1_0_serve(tmp_path, monkeypatch, draft):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    values = {"native_device": "gpu", "tokenizer": "tokenizers/glimmer_1_0"}
    if draft:
        (tmp_path / draft).write_bytes(b"ptn")
        values.update(dflash=True, dflash_draft=str(tmp_path / draft))
    unset = glimmer.server_options(model, load_settings(values))
    # Unset, a 1.0 serve is exactly as before: no KV option at all.
    assert "--kv-storage" not in unset and load_settings(values).native_kv_storage == "fp16"
    monkeypatch.setattr(glimmer, "native_kv_q4_1_supported", lambda: True)
    q4_1 = glimmer.server_options(model, load_settings({**values, "native_kv_storage": "q4_1"}))
    device = unset.index("--native-device")
    assert q4_1 == [*unset[:device + 2], "--kv-storage", "q4_1", *unset[device + 2:]]
    assert flag(q4_1, "--hf-tokenizer").endswith("glimmer_1_0")


USAGE = "usage: serve_batching [-h] --worker-bin WORKER_BIN [--kv-storage {fp32,q4_gs32_zpf16,q4_1}]"


@pytest.mark.parametrize(("printed", "raised", "supported"), [
    ("", None, True),
    # Accepted: the placeholder worker path fails a later check.
    (f"{USAGE}\nserve_batching: error: --worker-bin must name an executable file or command on PATH", SystemExit, True),
    (f"{USAGE}\nserve_batching: error: --kv-storage and --kv-quant-impl need --backend mlx or cuda; use --native-kv-dtype",
     SystemExit, False),
    # Unknown: the probe did not run, or stopped before it could reach the KV check.
    ("", RuntimeError, None),
    (f"{USAGE}\nserve_batching: error: the following arguments are required: --session-dir", SystemExit, None),
])
def test_q4_1_kv_needs_a_launcher_seen_to_accept_it(monkeypatch, printed, raised, supported):
    import sys
    import types

    def parse(options):
        assert options[options.index("--backend") + 1] == "native" and flag(options, "--kv-storage") == "q4_1"
        print(printed, file=sys.stderr)
        if raised is not None:
            raise raised(2)

    vendor = types.ModuleType("muse_inference._vendor")
    package = types.ModuleType("muse_inference._vendor.glimmer")
    package.serve_batching = types.SimpleNamespace(_parse_args=parse)
    vendor.glimmer = package
    monkeypatch.setitem(sys.modules, "muse_inference._vendor", vendor)
    monkeypatch.setitem(sys.modules, "muse_inference._vendor.glimmer", package)
    glimmer.native_kv_q4_1_supported.cache_clear()
    try:
        assert glimmer.native_kv_q4_1_supported() is supported
    finally:
        glimmer.native_kv_q4_1_supported.cache_clear()


def test_the_q4_1_kv_probe_agrees_with_the_staged_launcher(tmp_path):
    from importlib.util import find_spec

    if find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: needs the staged serving launcher")
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    glimmer.native_kv_q4_1_supported.cache_clear()
    try:
        if glimmer.native_kv_q4_1_supported():
            options = glimmer.server_options(model, load_settings({"native_device": "gpu", "native_kv_storage": "q4_1"}))
            assert parsed_by_the_launcher(options).kv_storage == "q4_1"
        else:
            options = glimmer.server_options(model, load_settings({"native_device": "gpu"}))
            with pytest.raises(SystemExit):
                parsed_by_the_launcher([*options, "--kv-storage", "q4_1"])
    finally:
        glimmer.native_kv_q4_1_supported.cache_clear()


def test_cpu_threads_are_for_ptn_models_and_never_negative(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({"native_cpu_threads": 16}))
    # The launcher refuses --native-cpu-threads for a non-native backend.
    assert "--native-cpu-threads" not in options
    with pytest.raises(ValueError):
        load_settings({"native_cpu_threads": -1})


def test_serve_takes_the_cpu_threads(tmp_path, monkeypatch):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--native-cpu-threads", "8"]) == 0
    assert serve.call_args.args[1].native_cpu_threads == 8
    assert main(["serve", "--model", str(model)]) == 0
    assert serve.call_args.args[1].native_cpu_threads == 0


def test_serve_takes_the_dflash_stats_flag(tmp_path, monkeypatch):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--native-dflash-stats"]) == 0
    assert serve.call_args.args[1].native_dflash_stats is True
    assert main(["serve", "--model", str(model)]) == 0
    assert serve.call_args.args[1].native_dflash_stats is False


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


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
@pytest.mark.parametrize("dflash", [True, False])
def test_explicit_draft_is_refused_for_a_pte(tmp_path, monkeypatch, system, dflash):
    # The same flags behave alike on every platform, with DFlash on or off.
    monkeypatch.setattr(platform, "system", lambda: system)
    draft = tmp_path / "dflash.ptn"
    draft.write_bytes(b"draft")
    with pytest.raises(ValueError, match="--dflash-draft is for .ptn models"):
        glimmer.server_options(tmp_path / "model.pte", load_settings({"dflash": dflash, "dflash_draft": str(draft)}))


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


@pytest.mark.parametrize(("extra", "drafts"), [([], 15), (["--dflash-n-draft", "7"], 7)])
def test_local_ptn_on_linux_takes_the_cuda_table_draft_count(tmp_path, monkeypatch, extra, drafts):
    """[backends.cuda] applies on any Linux host: a local .ptn served with its draft and no pulled
    selection gets that table's dflash_n_draft unless an option sets one."""
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    (tmp_path / "dflash.ptn").write_bytes(b"draft")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), *extra]) == 0
    settings = serve.call_args.args[1]
    assert (settings.dflash, settings.dflash_n_draft) == (True, drafts)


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
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "rocm")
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


@pytest.mark.parametrize("backend", ["cuda", None])
def test_ptn_serving_needs_a_worker_built_with_the_native_backend(tmp_path, monkeypatch, backend):
    # Every launcher lists native; the CUDA and Metal wheels build the worker without it.
    fake_launcher(monkeypatch, "usage: serve_batching.py [--backend {mlx,cuda,native}]")
    monkeypatch.setattr(glimmer, "installed_backend", lambda: backend)
    try:
        assert glimmer.native_serving_supported() is False
        with pytest.raises(ValueError, match="cannot serve .ptn models"):
            glimmer.build_app(tmp_path / "glimmer.ptn", load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("provenance", "backend"), [
    ('{"backend": "rocm", "revision": "abc"}', "rocm"),
    ('{"backend": "cuda"}', "cuda"),
    ('{"revision": "abc"}', None),
    ("not json", None),
    ("[]", None),
    (None, None),
])
def test_installed_backend_reads_the_wheel_provenance(tmp_path, monkeypatch, provenance, backend):
    from muse_inference import resources

    package = tmp_path / "muse_inference"
    (package / "_vendor").mkdir(parents=True)
    if provenance is not None:
        (package / "_vendor/provenance.json").write_text(provenance)
    monkeypatch.setattr(resources, "__file__", str(package / "resources.py"))
    assert resources.installed_backend() == backend


@pytest.mark.parametrize(("provenance", "version"), [
    ('{"backend": "rocm", "rocm_version": "6.4"}', "6.4"),
    ('{"backend": "cuda"}', None),
    ('{"backend": "rocm", "rocm_version": 10}', None),
    ("not json", None),
    (None, None),
])
def test_installed_rocm_version_reads_the_wheel_provenance(tmp_path, monkeypatch, provenance, version):
    from muse_inference import resources

    package = tmp_path / "muse_inference"
    (package / "_vendor").mkdir(parents=True)
    if provenance is not None:
        (package / "_vendor/provenance.json").write_text(provenance)
    monkeypatch.setattr(resources, "__file__", str(package / "resources.py"))
    assert resources.installed_rocm_version() == version


def test_launcher_help_is_read_without_color(monkeypatch):
    import os
    import sys

    usage = "usage: serve_batching.py [--backend {mlx,cuda,native}]"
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


ROCM_6, ROCM_7 = glimmer.ROCM_RUNTIME_LIBRARIES["6"], glimmer.ROCM_RUNTIME_LIBRARIES["7"]
CORE = ("_rocm_sdk_core/lib/libamdhip64.so.7",)
BLAS = ("_rocm_sdk_libraries/lib/libhipblas.so.3", "_rocm_sdk_libraries/lib/librocblas.so.5")


@pytest.fixture
def rocm(tmp_path, monkeypatch):
    """Runtime wheels in this environment's site-packages or the user site, and system ROCm trees."""
    import sys
    import sysconfig

    def wheel(name, *files, site="site", version="10.0.0"):
        site = tmp_path / site
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        for file in files:
            (site / file).parent.mkdir(parents=True, exist_ok=True)
            (site / file).write_bytes(b"elf")
        (info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
        return site

    def system(root, names=ROCM_7, version="10.0.0-26", record="info"):
        path = tmp_path / root / "lib"
        path.mkdir(parents=True, exist_ok=True)
        for name in names:
            (path / name).write_bytes(b"elf")
        if record == "info":
            (path.parent / ".info").mkdir(exist_ok=True)
            (path.parent / ".info/version").write_text(f"{version}\n")
        elif record == "header":
            (path.parent / "include/rocm-core").mkdir(parents=True, exist_ok=True)
            major, minor, patch = (version.split("-")[0].split(".") + ["0", "0"])[:3]
            (path.parent / "include/rocm-core/rocm_version.h").write_text(
                f"#ifndef ROCM_VERSION_H\n#define ROCM_VERSION_MAJOR   {major}\n#define ROCM_VERSION_MINOR   {minor}\n"
                f"#define ROCM_VERSION_PATCH   {patch}\n#endif\n")
        return path

    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), str(tmp_path / "user-site"), sysconfig.get_path("stdlib")])
    monkeypatch.setattr(glimmer, "DEFAULT_ROCM", tmp_path / "opt-rocm")
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: "10.0")
    return SimpleNamespace(wheel=wheel, system=system)


def worker_path(env=None):
    """LD_LIBRARY_PATH in the environment serve gives the worker; its own stays unchanged."""
    before = dict(glimmer.os.environ)
    env = glimmer.use_rocm_runtime(env)
    assert dict(glimmer.os.environ) == before
    return (glimmer.os.environ if env is None else env)["LD_LIBRARY_PATH"]


def test_runtime_wheels_in_this_environment_go_first(rocm, monkeypatch, capsys):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system").parent))
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    assert worker_path() == f"{core}:{libraries}:/existing/lib"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


@pytest.mark.parametrize("layout", ["architecture wheel", "user site"])
def test_runtime_wheels_are_found_from_their_installed_files(rocm, monkeypatch, layout):
    if layout == "architecture wheel":
        # AMD's gfx1151 wheels hold the BLAS libraries in a directory named for the architecture.
        site = rocm.wheel("rocm-sdk-core", *CORE)
        rocm.wheel("rocm-sdk-libraries-gfx1151", *(file.replace("libraries/", "libraries_gfx1151/") for file in BLAS))
        libraries = site / "_rocm_sdk_libraries_gfx1151/lib"
    else:
        site = rocm.wheel("rocm-sdk-core", *CORE, site="user-site")
        rocm.wheel("rocm-sdk-libraries", *BLAS, site="user-site")
        libraries = site / "_rocm_sdk_libraries/lib"
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system").parent))
    assert worker_path() == f"{site / '_rocm_sdk_core/lib'}:{libraries}:/existing/lib"


@pytest.mark.parametrize("wheels", ["core only", "no BLAS libraries", "another package's copy"])
def test_incomplete_runtime_wheels_fall_back_to_a_system_rocm(rocm, monkeypatch, wheels):
    if wheels == "another package's copy":
        rocm.wheel("torch", *(f"torch/lib/{name}" for name in ROCM_7))
    else:
        rocm.wheel("rocm-sdk-core", *CORE)
    if wheels == "no BLAS libraries":
        rocm.wheel("rocm-sdk-libraries", "_rocm_sdk_libraries/lib/LICENSE")
    system = rocm.system("system")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize("variable", [True, False])
def test_system_rocm_is_used_without_the_runtime_wheels(rocm, monkeypatch, variable):
    if variable:
        system = rocm.system("system")
        monkeypatch.setenv("ROCM_PATH", str(system.parent))
        monkeypatch.setattr(glimmer, "DEFAULT_ROCM", system.parent.parent / "absent")
    else:
        system = rocm.system("opt-rocm")
        monkeypatch.setenv("ROCM_PATH", str(rocm.system("without-blas", names=ROCM_7[:1]).parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_an_older_rocm_is_left_alone(rocm, capsys):
    rocm.system("opt-rocm", names=ROCM_6)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("worker", "chosen"), [("6.4", "system"), ("7.1", "wheels"), ("10.0", "wheels")])
def test_the_runtime_has_the_sonames_of_the_workers_rocm_release(rocm, monkeypatch, worker, chosen):
    # The runtime wheels of the worker's release (7.x sonames for 7 and 10), and a ROCm 6.4 under $ROCM_PATH.
    version = "7.1.0" if worker == "7.1" else "10.0.0"
    site = rocm.wheel("rocm-sdk-core", *CORE, version=version)
    rocm.wheel("rocm-sdk-libraries", *BLAS, version=version)
    system = rocm.system("rocm-6.4", names=ROCM_6, version="6.4.1-120")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    wheels = f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}"
    assert worker_path() == f"{wheels if chosen == 'wheels' else system}:/existing/lib"


@pytest.mark.parametrize("worker", ["6.4", "9.0", None], ids=["6.4 worker", "unknown release", "not a ROCm wheel"])
def test_a_worker_without_its_rocm_runtime_here_is_left_alone(rocm, capsys, monkeypatch, worker):
    # Only the 7.x runtime, in the wheels and in /opt/rocm.
    rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    rocm.system("opt-rocm")
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("fallback", ["system", "none"])
def test_runtime_wheels_of_another_rocm_release_are_not_used(rocm, monkeypatch, capsys, fallback):
    # ROCm 7.x wheels have the sonames of a ROCm 10.0 worker's libraries, but are not its runtime.
    rocm.wheel("rocm-sdk-core", *CORE, version="7.2.0")
    rocm.wheel("rocm-sdk-libraries", *BLAS, version="7.2.0rc1")
    if fallback == "system":
        system = rocm.system("system")
        monkeypatch.setenv("ROCM_PATH", str(system.parent))
        assert worker_path() == f"{system}:/existing/lib"
    else:
        assert worker_path() == "/existing/lib"
        assert capsys.readouterr().err == ""


def test_runtime_wheels_of_the_workers_release_are_used_beside_another_releases(rocm):
    rocm.wheel("rocm-sdk-core", *CORE, site="user-site", version="7.2.0")
    rocm.wheel("rocm-sdk-libraries", *BLAS, site="user-site", version="7.2.0")
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    assert worker_path() == f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/existing/lib"


def test_the_selected_runtime_wheels_record_their_version(rocm):
    rocm.wheel("rocm-sdk-core", "_rocm_sdk_core/lib/libamdhip64.so.7", version="7.2.0")
    user = rocm.wheel("rocm-sdk-core", "_rocm_sdk_core/lib/libamdhip64.so.7", site="user-site")
    rocm.wheel("rocm-sdk-libraries", "_rocm_sdk_libraries/lib/libhipblas.so.3",
               "_rocm_sdk_libraries/lib/librocblas.so.5", site="user-site")
    runtime = glimmer.rocm_runtime()
    assert runtime.libraries["libamdhip64.so.7"] == user / "_rocm_sdk_core/lib"
    assert runtime.version == "10.0.0"


@pytest.mark.parametrize("wheel", ["rocm-sdk-core", "rocm-sdk-libraries"])
def test_runtime_wheels_mixing_rocm_releases_are_not_used(rocm, monkeypatch, wheel):
    for name, files in (("rocm-sdk-core", CORE), ("rocm-sdk-libraries", BLAS)):
        rocm.wheel(name, *files, version="7.2.0" if name == wheel else "10.0.0")
    system = rocm.system("opt-rocm")
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize(("record", "version"), [
    ("info", "7.2.0-42"), ("header", "7.2.0"), (None, None), ("info", "unknown"),
], ids=["7.x version file", "7.x version header", "no version", "unparsable version"])
def test_a_system_rocm_of_another_or_unknown_release_is_not_used(rocm, monkeypatch, capsys, record, version):
    # A ROCm 7.x tree (or one that does not say) under $ROCM_PATH, for a ROCm 10.0 worker.
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system", version=version, record=record).parent))
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""
    # The next root of the worker's release is used instead.
    system = rocm.system("opt-rocm")
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize(("worker", "version", "names"), [
    ("10.0", "10.0.0", ROCM_7), ("10.1", "10.0.1", ROCM_7), ("7.1", "7.1.1", ROCM_7), ("6.4", "6.4.3", ROCM_6),
])
@pytest.mark.parametrize("record", ["info", "header"])
def test_a_system_rocm_of_the_workers_release_is_used(rocm, monkeypatch, worker, version, names, record):
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    system = rocm.system("system", names=names, version=version, record=record)
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_the_version_header_names_a_system_rocms_release(rocm, monkeypatch):
    # The header wins over a stale .info/version.
    system = rocm.system("system", version="7.2.0-1")
    rocm.system("system", version="10.0.0", record="header")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_runtime_sonames_match_the_packaging():
    import runpy
    from pathlib import Path

    linux = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/linux.py"))
    assert glimmer.ROCM_SONAMES == linux["ROCM_SONAMES"]
    assert {line: set(names) for line, names in glimmer.ROCM_RUNTIME_LIBRARIES.items()} == linux["ROCM_RUNTIME_LIBRARIES"]


@pytest.mark.parametrize("host", ["nothing", "empty ROCM_PATH", "core wheel only"])
def test_a_host_without_the_rocm_runtime_is_left_alone(rocm, monkeypatch, capsys, host):
    # A CPU-only host: no complete runtime in the wheels, $ROCM_PATH or /opt/rocm.
    if host == "empty ROCM_PATH":
        monkeypatch.setenv("ROCM_PATH", str(rocm.system("system", names=()).parent))
    if host == "core wheel only":
        rocm.wheel("rocm-sdk-core", *CORE)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


def test_the_runtime_goes_first_as_one_group(rocm, monkeypatch, capsys):
    # Adding only the missing BLAS directory would put the system's HIP before the wheels' own.
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    system = rocm.system("system")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{system}:{core}")
    assert worker_path() == f"{core}:{libraries}:{system}"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


def test_the_runtime_goes_on_a_copy_of_the_given_environment(rocm):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    given = {"LD_LIBRARY_PATH": "/given/lib", "OTHER": "1"}
    env = glimmer.use_rocm_runtime(given)
    assert env == {"LD_LIBRARY_PATH": f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/given/lib", "OTHER": "1"}
    assert given == {"LD_LIBRARY_PATH": "/given/lib", "OTHER": "1"}
    assert glimmer.use_rocm_runtime(env) is env


@pytest.mark.parametrize("launch", ["starts", "fails"])
def test_only_the_worker_gets_the_rocm_runtime(rocm, tmp_path, monkeypatch, launch):
    import sys
    import types

    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    launched = []

    def parse(argv):
        if launch == "fails":
            raise SystemExit(2)
        return SimpleNamespace(hf_tokenizer=str(glimmer.resource_path("tokenizers/glimmer_1_0")))

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    launcher.build_app_from_args = lambda args, **kwargs: launched.append(kwargs["worker_env"])
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "server_options", lambda model, settings: [])
    monkeypatch.setattr(glimmer, "native_serving_supported", lambda: True)
    before = dict(glimmer.os.environ)
    settings = load_settings({"native_device": "cpu"})
    if launch == "fails":
        with pytest.raises(SystemExit):
            glimmer._build_chat_app(tmp_path / "glimmer.ptn", settings, api_dialect="openai", evict_idle_sessions=False)
    else:
        glimmer._build_chat_app(tmp_path / "glimmer.ptn", settings, api_dialect="openai", evict_idle_sessions=False)
        (env,) = launched
        assert env.get("ET_CUDA_ENABLE_HELION_ATTENTION") == before.get("ET_CUDA_ENABLE_HELION_ATTENTION")
        assert env["LD_LIBRARY_PATH"] == f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/existing/lib"
    assert dict(glimmer.os.environ) == before


@pytest.mark.parametrize("order", ["core first", "libraries first", "repeated"])
def test_runtime_already_leading_the_loader_path_is_not_added_twice(rocm, monkeypatch, capsys, order):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    leading = {"core first": f"{core}:{libraries}", "libraries first": f"{libraries}:{core}",
               "repeated": f"{libraries}:{libraries}:{core}"}[order]
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{leading}:/existing/lib:{core}")
    assert worker_path() == f"{leading}:/existing/lib:{core}"
    assert capsys.readouterr().err == ""
    given = {"LD_LIBRARY_PATH": f"{leading}:/given/lib"}
    assert glimmer.use_rocm_runtime(given) is given


@pytest.mark.parametrize("given", [False, True], ids=["this environment", "given environment"])
def test_runtime_later_on_the_loader_path_moves_first(rocm, monkeypatch, capsys, given):
    # An earlier directory's libraries of the same names would load instead of the runtime's.
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    other = rocm.system("other")
    path = f"{other}:{libraries}:/existing/lib:{core}"
    if given:
        env = {"LD_LIBRARY_PATH": path, "OTHER": "1"}
        assert glimmer.use_rocm_runtime(env) == {"LD_LIBRARY_PATH": f"{core}:{libraries}:{other}:/existing/lib", "OTHER": "1"}
        assert env == {"LD_LIBRARY_PATH": path, "OTHER": "1"}
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH", path)
        assert worker_path() == f"{core}:{libraries}:{other}:/existing/lib"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


def test_a_system_runtime_after_another_directory_moves_first(rocm, monkeypatch):
    # B/lib before the selected A/lib: A/lib:B/lib.
    selected, other = rocm.system("A"), rocm.system("B")
    monkeypatch.setenv("ROCM_PATH", str(selected.parent))
    assert worker_path({"LD_LIBRARY_PATH": f"{other}:{selected}"}) == f"{selected}:{other}"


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
    runtime_lookup = Mock(side_effect=lambda env: order.append("runtime") or {"LD_LIBRARY_PATH": "/rocm/lib"})
    device_choice = Mock(side_effect=lambda settings, env: order.append(("probe", env)) or settings)
    monkeypatch.setattr(glimmer, "use_rocm_runtime", runtime_lookup)
    monkeypatch.setattr(glimmer, "resolve_native_device", device_choice)
    with pytest.raises(Stop):
        glimmer.build_app(tmp_path / name, load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    # The probe only sees a ROCm GPU with the runtime on the worker's library path.
    assert order == (["runtime", ("probe", {"LD_LIBRARY_PATH": "/rocm/lib"})] if called else [])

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
    monkeypatch.setattr(glimmer, "use_rocm_runtime", lambda env: env)
    monkeypatch.setattr(glimmer, "resolve_native_device", lambda settings, env: settings.model_copy(update={"native_device": device}))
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
    # The worker reports an integrated GPU (an APU) as igpu and serves on it.
    ("auto", [("cpu", "cpu"), ("igpu", "rocm:0")], "gpu"),
    ("gpu", [("cpu", "cpu"), ("igpu", "rocm:0")], "gpu"),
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
    ("auto", [], 1, "its CPU backend did not load: libggml-hip.so"),
    # The worker needs its CPU backend for GPU serving too.
    ("auto", [("gpu", "rocm:0")], 1, "its CPU backend did not load: libggml-hip.so"),
    ("gpu", [("gpu", "rocm:0")], 1, "its CPU backend did not load: libggml-hip.so"),
    ("auto", [("cpu", "cpu"), ("gpu", "rocm:0")], 1, "device check failed with exit code 1: libggml-hip.so"),
], ids=["no gpu", "nothing loaded", "gpu without cpu", "explicit gpu without cpu", "failed with both"])
def test_a_missing_device_is_refused_with_the_reasons(monkeypatch, requested, devices, returncode, error):
    monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: device_report(devices, [HIP_MISSING], returncode))
    with pytest.raises(ValueError, match=error):
        glimmer.resolve_native_device(load_settings({"native_device": requested}))


MALFORMED_REPORTS = {
    "null devices": {"schema": 1, "devices": None, "issues": []},
    "null issues": {"schema": 1, "devices": [{"type": "cpu"}], "issues": None},
    "device not an object": {"schema": 1, "devices": ["cpu"], "issues": []},
    "issue not an object": {"schema": 1, "devices": [{"type": "cpu"}], "issues": ["libggml-hip.so"]},
}


@pytest.mark.parametrize("result", ["old worker", "not json", "schema 2", "missing worker", "hung worker", *MALFORMED_REPORTS])
def test_a_worker_without_a_report_keeps_the_requested_device(monkeypatch, result):
    import json
    import subprocess

    def run(*args, **kwargs):
        if result == "missing worker":
            raise FileNotFoundError(args[0][0])
        if result == "hung worker":
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        reports = {"old worker": "", "not json": "{not json\n", "schema 2": json.dumps({"schema": 2, "devices": []}) + "\n"}
        reports.update({name: json.dumps(report) + "\n" for name, report in MALFORMED_REPORTS.items()})
        return subprocess.CompletedProcess([], 1, stdout=reports[result], stderr="ERROR: unknown command line flag 'native_list_devices'")

    monkeypatch.setattr(glimmer.subprocess, "run", run)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "auto"


def test_an_old_worker_and_a_failed_report_are_told_apart():
    import subprocess

    old = subprocess.CompletedProcess([], 1, stdout="", stderr="ERROR: unknown command line flag 'native_list_devices'\n")
    assert glimmer.parse_device_report(old) is None
    assert glimmer.choose_native_device(load_settings({"native_device": "auto"}), None).native_device == "auto"
    failed = glimmer.parse_device_report(device_report([("gpu", "rocm:0")], [("libggml-cpu-x64.so", "undefined symbol")], 1))
    assert failed == glimmer.DeviceReport(frozenset({"gpu"}), "libggml-cpu-x64.so: undefined symbol", 1)
    for requested in ("auto", "gpu"):
        with pytest.raises(ValueError, match="CPU backend did not load: libggml-cpu-x64.so: undefined symbol"):
            glimmer.choose_native_device(load_settings({"native_device": requested}), failed)


def test_a_worker_without_the_native_backend_is_refused(monkeypatch):
    import subprocess

    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="batching worker failed: this build has no native backend\n")
    monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: failed)
    with pytest.raises(ValueError, match="cannot serve .ptn models: its worker lacks ExecuTorch's native backend"):
        glimmer.resolve_native_device(load_settings({"native_device": "auto"}))


def test_cpu_serving_never_probes_the_worker(monkeypatch):
    probe = Mock()
    monkeypatch.setattr(glimmer.subprocess, "run", probe)
    assert glimmer.resolve_native_device(load_settings({"native_device": "cpu"})).native_device == "cpu"
    assert not probe.called


def test_the_probe_runs_the_packaged_worker_alone(monkeypatch):
    calls = []
    monkeypatch.setattr(glimmer.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs)) or device_report([("cpu", "cpu")]))
    glimmer.probe_native_devices(glimmer.native_dir() / "muse_glimmer_batching_worker", {"LD_LIBRARY_PATH": "/rocm/lib"})
    (argv, kwargs), = calls
    assert argv[1:] == ["--backend=native", "--native_list_devices"]
    assert kwargs["stdin"] is glimmer.subprocess.DEVNULL and kwargs["timeout"] > 0
    # It loads the worker's backends in the environment the worker serves with.
    assert kwargs["env"] == {"LD_LIBRARY_PATH": "/rocm/lib"}



@pytest.fixture
def amd_host(tmp_path, monkeypatch):
    """A host with the given GPUs, serving with AMD's runtime wheels or a system ROCm."""
    def make(versions, kernels=(), runtime="wheels", blas="_rocm_sdk_libraries/lib"):
        nodes = tmp_path / "kfd"
        for index, version in enumerate([0, *versions]):  # node 0 is the CPU
            (nodes / str(index)).mkdir(parents=True)
            (nodes / str(index) / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {version}\nunique_id {index}\n")
        site = tmp_path / "site"
        libraries = site / (blas if runtime == "wheels" else "opt-rocm/lib")
        for name in kernels:
            path = libraries / "rocblas/library" / name
            if name.endswith("/"):
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"kernels")
        hip = site / "_rocm_sdk_core/lib" if runtime == "wheels" else libraries
        found = glimmer.RocmRuntime(dict(zip(ROCM_7, (hip, libraries, libraries))), wheels=runtime == "wheels",
                                    version="10.0.0" if runtime == "wheels" else "")
        monkeypatch.setattr(glimmer, "KFD_TOPOLOGY", nodes)
        for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCBLAS_TENSILE_LIBPATH"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(glimmer, "rocm_runtime", lambda: found)
        # Another release's core wheel is installed too; the hint names the selected wheels' version.
        monkeypatch.setattr(glimmer.metadata, "version", lambda name: "7.2.0")
        monkeypatch.setattr(glimmer.subprocess, "run", lambda *args, **kwargs: device_report([("cpu", "cpu"), ("gpu", "rocm:0")]))

    return make


def test_architecture_names_come_from_kfd_topology(amd_host):
    amd_host([90402, 90500, 90010, 110000, 90402])
    assert glimmer.gpu_architectures() == {"gfx942", "gfx950", "gfx90a", "gfx1100"}


@pytest.mark.parametrize(("versions", "kernels"), [
    ([90402], ["gfx942/TensileLibrary_Type_HH_Contraction_gfx942.dat"]),
    ([110000], ["TensileLibrary_Type_HH_Contraction_gfx1100.dat"]),
    ([110501], ["gfx1151/TensileLibrary_Type_I8I_HPA_Contraction_l_Alik_Bjlk_Cijk_Dijk_gfx1151.dat"]),
    ([90402, 110000], ["gfx942/Kernels.so-000-gfx942.hsaco", "Kernels.so-000-gfx1100.hsaco"]),
], ids=["per-arch folder", "named files", "Strix Halo", "both"])
def test_gpus_with_rocblas_kernels_serve_on_the_gpu(amd_host, capsys, versions, kernels):
    amd_host(versions, kernels)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("versions", "kernels", "missing"), [
    ([90500], [], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([90500], ["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([110501], ["gfx1100/Kernels.so-000-gfx1100.hsaco"], "gfx1151; install rocm-sdk-device-gfx1151==10.0.0"),
    ([90402, 90500], ["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx950; install rocm-sdk-device-gfx950==10.0.0"),
    ([90402, 110000], [], "gfx1100, gfx942; install rocm-sdk-device-gfx1100==10.0.0 and rocm-sdk-device-gfx942==10.0.0"),
], ids=["none installed", "wrong architecture", "Strix Halo with gfx1100", "one of two", "both missing"])
def test_missing_rocblas_kernels_fall_back_to_the_cpu_or_refuse(amd_host, capsys, versions, kernels, missing):
    amd_host(versions, kernels)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "cpu"
    err = capsys.readouterr().err
    assert f"no GPU for the native worker (the ROCm runtime has no rocBLAS kernels for {missing} from AMD's package index)" in err
    assert "serving on the CPU" in err
    with pytest.raises(ValueError, match=f"cannot use the GPU: the ROCm runtime has no rocBLAS kernels for {missing}"):
        glimmer.resolve_native_device(load_settings({"native_device": "gpu"}))


@pytest.mark.parametrize(("visible", "chosen"), [
    ({}, "cpu"),
    ({"HIP_VISIBLE_DEVICES": "0"}, "gpu"),
    ({"CUDA_VISIBLE_DEVICES": "0"}, "gpu"),
    ({"ROCR_VISIBLE_DEVICES": "0"}, "gpu"),
    ({"ROCR_VISIBLE_DEVICES": "GPU-0000000000000001"}, "gpu"),
    ({"ROCR_VISIBLE_DEVICES": "1"}, "cpu"),
    ({"ROCR_VISIBLE_DEVICES": "1,0", "HIP_VISIBLE_DEVICES": "1"}, "gpu"),
    ({"ROCR_VISIBLE_DEVICES": "1,0", "HIP_VISIBLE_DEVICES": "0"}, "cpu"),
    ({"ROCR_VISIBLE_DEVICES": "0,bogus,1"}, "gpu"),
], ids=["all visible", "hip index", "cuda index", "rocr index", "rocr uuid", "rocr hides the gpu with kernels",
        "hip indexes the rocr list", "hip picks the gpu without kernels", "list ends at an invalid entry"])
def test_the_kernel_check_covers_only_the_gpus_the_worker_can_see(amd_host, monkeypatch, capsys, visible, chosen):
    # gfx1100 has its kernels; the second GPU (gfx1036, e.g. an iGPU) has none.
    amd_host([110000, 100306], ["gfx1100/Kernels.so-000-gfx1100.hsaco"])
    for name, value in visible.items():
        monkeypatch.setenv(name, value)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == chosen
    if chosen == "cpu":
        assert "no rocBLAS kernels for gfx1036" in capsys.readouterr().err
    else:
        assert glimmer.resolve_native_device(load_settings({"native_device": "gpu"})).native_device == "gpu"


@pytest.mark.parametrize("kernels", [
    ["gfx942/"],
    ["gfx942/nested/"],
    ["gfx942/nested/Kernels.so-000-gfx942.hsaco"],
    ["gfx942/README", "README-gfx942.txt"],
], ids=["empty folder", "empty subfolder", "kernels only in a subfolder", "no kernel files"])
def test_a_gpu_folder_without_kernel_files_has_no_kernels(amd_host, capsys, kernels):
    amd_host([90402], kernels)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "cpu"
    assert "no rocBLAS kernels for gfx942; install rocm-sdk-device-gfx942==10.0.0" in capsys.readouterr().err


@pytest.mark.parametrize(("kernels", "unreadable", "method", "error"), [
    (["TensileLibrary_lazy_gfx942.dat"], "", "iterdir", PermissionError(13, "Permission denied")),
    (["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx942", "iterdir", PermissionError(13, "Permission denied")),
    (["gfx942/Kernels.so-000-gfx942.hsaco"], "gfx942", "is_dir", PermissionError(13, "Permission denied")),
    (["TensileLibrary_lazy_gfx942.dat"], "", "iterdir", OSError(5, "Input/output error")),
], ids=["library directory", "architecture folder", "folder that cannot be examined", "i/o error"])
def test_an_unreadable_kernel_directory_has_no_kernels(amd_host, tmp_path, monkeypatch, capsys, kernels, unreadable, method, error):
    # The kernels are there, but this process cannot list (or examine) the directory that holds them.
    amd_host([90402], kernels)
    blocked = tmp_path / "site/_rocm_sdk_libraries/lib/rocblas/library" / unreadable
    original = getattr(glimmer.Path, method)

    def refuse(self):
        if self == blocked:
            raise error
        return original(self)

    monkeypatch.setattr(glimmer.Path, method, refuse)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "cpu"
    err = capsys.readouterr().err
    assert "no GPU for the native worker (the ROCm runtime has no rocBLAS kernels for gfx942; install rocm-sdk-device-gfx942==10.0.0" in err
    assert "serving on the CPU" in err
    with pytest.raises(ValueError, match="cannot use the GPU: the ROCm runtime has no rocBLAS kernels for gfx942"):
        glimmer.resolve_native_device(load_settings({"native_device": "gpu"}))
    # Readable again, the same kernels serve on the GPU.
    monkeypatch.setattr(glimmer.Path, method, original)
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"


@pytest.mark.parametrize("kernels", [["gfx1151/TensileLibrary_lazy_gfx1151.dat"], []], ids=["installed", "missing"])
def test_kernels_are_checked_beside_the_wheels_rocblas(amd_host, capsys, kernels):
    # AMD's gfx1151 wheels put rocBLAS, and its kernels, in a directory named for the architecture.
    amd_host([110501], kernels, blas="_rocm_sdk_libraries_gfx1151/lib")
    chosen = glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device
    assert chosen == ("gpu" if kernels else "cpu")
    if not kernels:
        assert "no rocBLAS kernels for gfx1151; install rocm-sdk-device-gfx1151==10.0.0" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", ["wheels", "system"])
def test_rocblas_reads_its_kernels_from_rocblas_tensile_libpath(amd_host, tmp_path, monkeypatch, runtime):
    # The wheels hold no kernels for gfx942, but rocBLAS reads the ones the variable names.
    amd_host([90402], runtime=runtime)
    override = tmp_path / "system-kernels"
    (override / "gfx942").mkdir(parents=True)
    (override / "gfx942/TensileLibrary_lazy_gfx942.dat").write_bytes(b"kernels")
    monkeypatch.setenv("ROCBLAS_TENSILE_LIBPATH", str(override))
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "gpu"
    assert glimmer.resolve_native_device(load_settings({"native_device": "gpu"})).native_device == "gpu"


@pytest.mark.parametrize("runtime", ["wheels", "system"])
def test_rocblas_tensile_libpath_without_kernels_falls_back_or_refuses(amd_host, tmp_path, monkeypatch, capsys, runtime):
    # The wheels' own kernels do not count: rocBLAS reads only the directory the variable names.
    amd_host([90402], ["gfx942/TensileLibrary_lazy_gfx942.dat"], runtime=runtime)
    monkeypatch.setenv("ROCBLAS_TENSILE_LIBPATH", str(tmp_path / "elsewhere"))
    assert glimmer.resolve_native_device(load_settings({"native_device": "auto"})).native_device == "cpu"
    assert f"ROCBLAS_TENSILE_LIBPATH ({tmp_path / 'elsewhere'}) has no rocBLAS kernels for gfx942" in capsys.readouterr().err
    with pytest.raises(ValueError, match="cannot use the GPU: ROCBLAS_TENSILE_LIBPATH"):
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


def test_a_backend_a_test_sets_wins_over_the_suites_default(tmp_path, monkeypatch):
    # conftest pins no backend for every test; a test that sets one must get its ROCm behaviour.
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "rocm")
    with pytest.raises(ValueError, match="serves .ptn models only"):
        glimmer.server_options(tmp_path / "model.pte", load_settings({}))


def test_the_default_reply_limit_reaches_a_launcher_that_takes_it(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_default_max_tokens_supported", lambda: True)
    model = tmp_path / "glimmer.ptn"
    assert flag(glimmer.server_options(model, load_settings({})), "--default-max-tokens") == "16384"
    assert flag(glimmer.server_options(model, load_settings({"default_max_tokens": 64})), "--default-max-tokens") == "64"
    assert "--default-max-tokens" not in glimmer.server_options(model, load_settings({"default_max_tokens": 0}))


def test_an_older_launcher_keeps_its_own_reply_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_default_max_tokens_supported", lambda: False)
    assert "--default-max-tokens" not in glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({}))


def test_every_launch_passes_the_tested_image_patch_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    native = tmp_path / "glimmer.ptn"
    assert flag(glimmer.server_options(native, load_settings({})), "--max-vision-patches") == "4096"
    # A .pte gets it too, and a text-only model as well: the launcher accepts it either way.
    monkeypatch.setattr(glimmer, "installed_backend", lambda: None)
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Linux")
    pte = tmp_path / "model.pte"
    (tmp_path / "aoti_cuda_blob.ptd").write_bytes(b"ptd")
    assert flag(glimmer.server_options(pte, load_settings({})), "--max-vision-patches") == "4096"


def test_the_packaged_launcher_parses_the_image_patch_limit(tmp_path, monkeypatch):
    if "--max-vision-patches" not in glimmer.launcher_help():
        pytest.skip("The staged launcher has no --max-vision-patches")
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    assert parsed_by_the_launcher(glimmer.server_options(model, load_settings({}))).max_vision_patches == 4096


def test_the_packaged_launcher_parses_the_default_reply_limit(tmp_path, monkeypatch):
    if "--default-max-tokens" not in glimmer.launcher_help():
        pytest.skip("The staged launcher predates --default-max-tokens")
    assert glimmer.launcher_default_max_tokens_supported()
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    options = glimmer.server_options(model, load_settings({}))
    assert parsed_by_the_launcher(options).default_max_tokens == 16384
