# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from muse_inference import cli, intel_ze


def test_annul_pin_set():
    assert intel_ze.ANNUL_BRANCH == "main"
    assert intel_ze.ANNUL_PIN_COMMIT == "f069c9cdc3440f147929ced5561bb3fae74a7160"
    assert len(intel_ze.ANNUL_PIN_COMMIT) == 40


def test_plan_intel_pp_layers():
    assert intel_ze.plan_intel_pp_layers(52, 1) == [52]
    assert intel_ze.plan_intel_pp_layers(52, 2) == [26, 26]
    assert intel_ze.plan_intel_pp_layers(52, 3) == [18, 17, 17]
    assert intel_ze.plan_intel_pp_layers(52, 4) == [13, 13, 13, 13]
    with pytest.raises(ValueError):
        intel_ze.plan_intel_pp_layers(52, 0)
    with pytest.raises(ValueError):
        intel_ze.plan_intel_pp_layers(4, 5)


def test_parse_layer_counts_validation():
    assert intel_ze.parse_layer_counts("18,18,16", 3, 52) == [18, 18, 16]
    with pytest.raises(ValueError):
        intel_ze.parse_layer_counts("18,18", 3, 52)
    with pytest.raises(ValueError):
        intel_ze.parse_layer_counts("18,18,15", 3, 52)
    with pytest.raises(ValueError):
        intel_ze.parse_layer_counts("0,26,26", 3, 52)


def test_discover_intel_gpus(tmp_path: Path):
    for bdf, vendor, cls in [
        ("0000:01:00.0", "0x8086", "0x030000"),
        ("0000:02:00.0", "0x8086", "0x038000"),
        ("0000:81:00.0", "0x10de", "0x030000"),
        ("0000:82:00.0", "0x8086", "0x020000"),
        ("0000:03:00.0", "0x8086", "0x030000"),
    ]:
        d = tmp_path / bdf
        d.mkdir()
        (d / "vendor").write_text(vendor + "\n")
        (d / "class").write_text(cls + "\n")

    gpus = intel_ze.discover_intel_gpus(tmp_path)
    assert gpus == ["0000:01:00.0", "0000:02:00.0", "0000:03:00.0"]
    assert intel_ze.resolve_intel_devices(pp=1, sysfs_root=tmp_path) == ["0000:01:00.0"]
    assert intel_ze.resolve_intel_devices(pp=2, sysfs_root=tmp_path) == ["0000:01:00.0", "0000:02:00.0"]
    assert intel_ze.resolve_intel_devices(pp=3, sysfs_root=tmp_path) == gpus
    with pytest.raises(ValueError):
        intel_ze.resolve_intel_devices(pp=4, sysfs_root=tmp_path)
    with pytest.raises(ValueError):
        intel_ze.resolve_intel_devices(devices_spec="0000:01:00.0,0000:01:00.0", sysfs_root=tmp_path)


def test_build_annul_serve_argv_pp1_pp2_pp3():
    model = Path("/models/glimmer-mxfp4")
    asst = model / "assistant"
    zebin = Path("/opt/intel/muse_bmg_g31_bmg.bin")

    pp1 = intel_ze.build_annul_serve_argv(
        binary="/opt/intel/annul_muse_serve",
        model_dir=model,
        devices=["0000:01:00.0"],
        zebin=zebin,
        assistant_dir=asst,
        port=8019,
    )
    assert "--weights" in pp1 and pp1[pp1.index("--weights") + 1] == "mxfp4"
    assert "--ze-pci-bdf" in pp1 and pp1[pp1.index("--ze-pci-bdf") + 1] == "0000:01:00.0"
    assert "--pp-devices" not in pp1
    assert "--assistant" in pp1
    assert pp1[pp1.index("--dflash-tree-nodes") + 1] == "0"
    assert pp1[pp1.index("--verify-bucket") + 1] == "0"
    assert "--no-coupled-gumbel" in pp1
    assert "--kv-quant" in pp1 and pp1[pp1.index("--kv-quant") + 1] == "fp16"

    pp2 = intel_ze.build_annul_serve_argv(
        binary="/opt/intel/annul_muse_serve",
        model_dir=model,
        devices=["0000:01:00.0", "0000:02:00.0"],
        zebin=zebin,
        assistant_dir=asst,
        port=8019,
    )
    assert pp2[pp2.index("--pp-devices") + 1] == "0000:01:00.0,0000:02:00.0"
    assert pp2[pp2.index("--pp-layers") + 1] == "26,26"
    assert "--ze-pci-bdf" not in pp2

    pp3 = intel_ze.build_annul_serve_argv(
        binary="/opt/intel/annul_muse_serve",
        model_dir=model,
        devices=["0000:01:00.0", "0000:02:00.0", "0000:03:00.0"],
        zebin=zebin,
        assistant_dir=asst,
        port=8019,
        kv_quant="tq4",
        dflash_tree_nodes=16,
        verify_bucket=16,
        coupled_gumbel=True,
    )
    assert pp3[pp3.index("--pp-devices") + 1] == "0000:01:00.0,0000:02:00.0,0000:03:00.0"
    assert pp3[pp3.index("--pp-layers") + 1] == "18,17,17"
    assert pp3[pp3.index("--kv-quant") + 1] == "tq4"
    assert pp3[pp3.index("--dflash-tree-nodes") + 1] == "16"
    assert pp3[pp3.index("--verify-bucket") + 1] == "16"
    assert "--no-coupled-gumbel" not in pp3


def test_build_pack_mxfp4_argv_and_ocloc():
    pack = intel_ze.build_pack_mxfp4_argv(
        "/opt/intel/annul_muse_serve",
        Path("/models/hf-bf16"),
        Path("/models/mxfp4"),
        Path("/models/hf-assistant"),
    )
    assert pack == [
        "/opt/intel/annul_muse_serve",
        "--model", "/models/hf-bf16",
        "--pack-mxfp4", "/models/mxfp4",
        "--assistant", "/models/hf-assistant",
    ]
    ocloc = intel_ze.ocloc_compile_argv(Path("/src/keel/src/ze/muse_ze_kernels.cl"), Path("/out/muse_bmg_g31"))
    assert ocloc[:4] == ["ocloc", "compile", "-file", "/src/keel/src/ze/muse_ze_kernels.cl"]
    assert "bmg-g31" in ocloc


def test_serve_intel_ze_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    binary = tmp_path / "annul_muse_serve"
    binary.write_text("#!/bin/sh\n")
    model_dir = tmp_path / "mxfp4"
    model_dir.mkdir()
    zebin = tmp_path / "muse_bmg_g31_bmg.bin"
    zebin.write_bytes(b"")

    with pytest.raises(ValueError, match="muse_target.amuse"):
        intel_ze.serve_intel_ze(model_dir, binary=str(binary), zebin=str(zebin), devices_spec="0000:01:00.0")

    (model_dir / "muse_target.amuse").write_bytes(b"")

    with pytest.raises(ValueError, match="binary not found"):
        intel_ze.serve_intel_ze(
            model_dir, binary=str(tmp_path / "missing"), zebin=str(zebin), devices_spec="0000:01:00.0"
        )

    with pytest.raises(ValueError, match="zebin not found"):
        intel_ze.serve_intel_ze(
            model_dir, binary=str(binary), zebin=str(tmp_path / "missing.bin"), devices_spec="0000:01:00.0"
        )

    with pytest.raises(ValueError, match="assistant directory not found"):
        intel_ze.serve_intel_ze(
            model_dir,
            binary=str(binary),
            zebin=str(zebin),
            assistant_dir=str(tmp_path / "bad_asst"),
            devices_spec="0000:01:00.0",
        )

    seen: dict[str, object] = {}

    class DummyProc:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, env=None):
        seen["argv"] = argv
        seen["env"] = env
        return DummyProc()

    monkeypatch.delenv("ZE_ENABLE_PCI_ID_DEVICE_ORDER", raising=False)
    monkeypatch.setattr(intel_ze.subprocess, "Popen", fake_popen)

    rc = intel_ze.serve_intel_ze(
        model_dir,
        binary=str(binary),
        zebin=str(zebin),
        devices_spec="0000:01:00.0",
        dflash=True,
        dflash_n_draft=15,
    )
    assert rc == 0
    assert seen["env"]["ZE_ENABLE_PCI_ID_DEVICE_ORDER"] == "1"
    assert "--assistant" not in seen["argv"]


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["serve", "--intel-pp", "2"],
        ["serve", "--intel-kv-quant", "tq4"],
        ["serve", "--intel-devices", "0000:01:00.0"],
        ["serve", "--intel-ze", "--model", "/tmp/m", "opencode"],
        ["serve", "--intel-ze", "--model", "/tmp/m", "--launch", "pi"],
    ],
)
def test_cli_intel_ze_flag_guards(bad_argv: list[str]):
    with pytest.raises(SystemExit) as exc:
        cli.main(bad_argv)
    assert exc.value.code == 2
