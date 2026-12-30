# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Optional Intel Arc / Battlemage Level Zero backend adapter backed by Annul Catalyst-ZE.

Runs Meta's official checkpoint shapes converted to OCP MXFP4 (``muse_target.amuse`` +
optional ``assistant/muse_dflash2.amuse`` packed directly on CPU from Hugging Face BF16
safetensors via ``annul_muse_serve --pack-mxfp4``). Supports single-GPU (PP1) and
multi-GPU pipeline-parallel serving (PP2, PP3, ...) across Intel Xe2 GPUs.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Literal

ANNUL_REPO_URL = "https://github.com/Kith-Precision-Services/annul.git"
ANNUL_BRANCH = "main"
ANNUL_PIN_COMMIT = "f069c9cdc3440f147929ced5561bb3fae74a7160"

INTEL_PCI_VENDOR = "0x8086"
DISPLAY_PCI_CLASSES = ("0x0300", "0x0380")
DEFAULT_GLIMMER_LAYERS = 52
DEFAULT_OCLOC_DEVICE = "bmg-g31"


def discover_intel_gpus(sysfs_root: Path = Path("/sys/bus/pci/devices")) -> list[str]:
    """Return sorted PCI BDFs for Intel display/compute GPUs visible in sysfs."""
    if not sysfs_root.is_dir():
        return []
    found: list[str] = []
    for entry in sorted(sysfs_root.iterdir()):
        try:
            vendor = (entry / "vendor").read_text().strip().lower()
            pci_class = (entry / "class").read_text().strip().lower()
        except OSError:
            continue
        if vendor == INTEL_PCI_VENDOR and any(pci_class.startswith(p) for p in DISPLAY_PCI_CLASSES):
            found.append(entry.name)
    return found


def plan_intel_pp_layers(n_layers: int, n_devices: int) -> list[int]:
    """Split ``n_layers`` evenly across ``n_devices`` with remainder on earlier stages.

    For 52 layers:
      - 1 device  (PP1): [52]
      - 2 devices (PP2): [26, 26]
      - 3 devices (PP3): [18, 17, 17] (pass --intel-layers 18,18,16 to leave headroom on the tail stage for DFlash-2)
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if n_devices < 1:
        raise ValueError(f"n_devices must be >= 1, got {n_devices}")
    if n_devices > n_layers:
        raise ValueError(f"n_devices ({n_devices}) cannot exceed n_layers ({n_layers})")
    base, rem = divmod(n_layers, n_devices)
    return [base + (1 if i < rem else 0) for i in range(n_devices)]


def parse_layer_counts(spec: str, n_devices: int, n_layers: int) -> list[int]:
    """Parse and validate a comma-separated PP layer split."""
    raw = [part.strip() for part in spec.split(",") if part.strip()]
    try:
        counts = [int(part) for part in raw]
    except ValueError as exc:
        raise ValueError(f"Invalid --intel-layers value {spec!r}: expected comma-separated integers.") from exc
    if len(counts) != n_devices:
        raise ValueError(
            f"--intel-layers count ({len(counts)}) must match selected GPU count ({n_devices})."
        )
    if any(c < 1 for c in counts):
        raise ValueError(f"Every stage in --intel-layers must own at least 1 layer: {counts}")
    if sum(counts) != n_layers:
        raise ValueError(
            f"--intel-layers sum ({sum(counts)}) must equal model layer count ({n_layers})."
        )
    return counts


def resolve_intel_devices(
    devices_spec: str | None = None,
    pp: int | None = None,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> list[str]:
    """Resolve ordered Intel GPU PCI BDFs for PP1/PP2/PP3 execution."""
    if devices_spec:
        devices = [part.strip() for part in devices_spec.split(",") if part.strip()]
        if not devices:
            raise ValueError("--intel-devices must contain at least one PCI BDF.")
        if len(devices) != len(set(devices)):
            raise ValueError(f"Duplicate PCI BDF in --intel-devices: {devices_spec!r}")
    else:
        devices = discover_intel_gpus(sysfs_root)
        if not devices:
            raise ValueError("No Intel GPUs found under /sys/bus/pci/devices (vendor 0x8086).")
    if pp is not None:
        if pp < 1:
            raise ValueError(f"--intel-pp must be >= 1, got {pp}")
        if pp > len(devices):
            raise ValueError(
                f"Requested --intel-pp {pp}, but only {len(devices)} Intel GPU(s) available: {devices}"
            )
        return devices[:pp]
    return devices[:1]


def find_annul_binary(explicit: str | None = None) -> Path:
    """Locate ``annul_muse_serve`` from an explicit path, env var, or PATH."""
    candidate = explicit or os.environ.get("MUSE_INFERENCE_INTEL_BIN")
    if candidate:
        path = Path(candidate).expanduser()
        if not path.is_file():
            raise ValueError(f"Annul Catalyst-ZE binary not found: {path}")
        return path
    found = shutil.which("annul_muse_serve")
    if found:
        return Path(found)
    raise ValueError(
        "annul_muse_serve not found. Build the pinned Apache-2.0 Annul Catalyst-ZE runtime from "
        f"{ANNUL_REPO_URL} (see docs/intel.md) and pass --intel-binary or set MUSE_INFERENCE_INTEL_BIN."
    )


def ocloc_compile_argv(
    kernel_src: Path,
    out_prefix: Path,
    device: str = DEFAULT_OCLOC_DEVICE,
) -> list[str]:
    """Build the reproducible offline ``ocloc compile`` command for Catalyst-ZE."""
    include_dir = kernel_src.parent
    return [
        "ocloc",
        "compile",
        "-file",
        str(kernel_src),
        "-device",
        device,
        "-options",
        f"-cl-std=CL3.0 -cl-intel-greater-than-4GB-buffer-required -I {include_dir}",
        "-output",
        str(out_prefix),
    ]


def build_pack_mxfp4_argv(
    binary: str | Path,
    model_dir: Path,
    out_dir: Path,
    assistant_dir: Path | None = None,
) -> list[str]:
    """Build argv to pack official Meta BF16 safetensors into OCP MXFP4 ``.amuse`` files on CPU."""
    argv = [str(binary), "--model", str(model_dir), "--pack-mxfp4", str(out_dir)]
    if assistant_dir is not None:
        argv.extend(["--assistant", str(assistant_dir)])
    return argv


def build_annul_serve_argv(
    *,
    binary: str | Path,
    model_dir: Path,
    devices: list[str],
    layers: list[int] | None = None,
    n_layers: int = DEFAULT_GLIMMER_LAYERS,
    zebin: Path | None = None,
    assistant_dir: Path | None = None,
    dflash: bool = True,
    dflash_n_draft: int = 15,
    dflash_tree_nodes: int = 0,
    verify_bucket: int = 0,
    coupled_gumbel: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_id: str = "muse-glimmer-1.5",
    context: int = 131072,
    slots: int = 4,
    kv_quant: Literal["fp16", "tq4"] = "fp16",
) -> list[str]:
    """Build argv for serving official MXFP4 weights on 1..N Intel Arc / Battlemage GPUs."""
    if not devices:
        raise ValueError("At least one Intel GPU PCI BDF is required.")
    if layers is None:
        layers = plan_intel_pp_layers(n_layers, len(devices))
    elif len(layers) != len(devices) or sum(layers) != n_layers:
        raise ValueError(
            f"Layer split {layers} does not match {len(devices)} device(s) and {n_layers} layers."
        )
    if kv_quant not in ("fp16", "tq4"):
        raise ValueError(f"Unsupported Intel KV quant {kv_quant!r}: expected 'fp16' or 'tq4'.")

    argv = [str(binary), "--model", str(model_dir), "--weights", "mxfp4"]
    if zebin is not None:
        argv.extend(["--zebin", str(zebin)])
    if len(devices) == 1:
        argv.extend(["--ze-pci-bdf", devices[0]])
    else:
        argv.extend([
            "--pp-devices", ",".join(devices),
            "--pp-layers", ",".join(str(x) for x in layers),
        ])
    if dflash and assistant_dir is not None:
        argv.extend([
            "--assistant", str(assistant_dir),
            "--dflash-draft", str(max(1, min(15, dflash_n_draft))),
            "--dflash-tree-nodes", str(dflash_tree_nodes),
            "--verify-bucket", str(verify_bucket),
        ])
        if not coupled_gumbel:
            argv.append("--no-coupled-gumbel")
    argv.extend([
        "--serve",
        "--host", host,
        "--port", str(port),
        "--alias", model_id,
        "--ctx", str(context),
        "--slots", str(slots),
        "--kv-quant", kv_quant,
    ])
    return argv


def serve_intel_ze(
    model_dir: Path,
    *,
    binary: str | None = None,
    zebin: str | None = None,
    assistant_dir: str | None = None,
    pp: int | None = None,
    devices_spec: str | None = None,
    layers_spec: str | None = None,
    n_layers: int = DEFAULT_GLIMMER_LAYERS,
    dflash: bool = True,
    dflash_n_draft: int = 15,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_id: str = "muse-glimmer-1.5",
    context: int = 131072,
    slots: int = 4,
    kv_quant: Literal["fp16", "tq4"] = "fp16",
) -> int:
    """Launch ``annul_muse_serve`` with ordered Level Zero PCI device selection."""
    bin_path = find_annul_binary(binary)
    model_dir = model_dir.expanduser()
    if not (model_dir / "muse_target.amuse").is_file():
        raise ValueError(
            f"{model_dir / 'muse_target.amuse'} not found. Convert official Meta BF16 safetensors "
            "first with: annul_muse_serve --model <hf_dir> --pack-mxfp4 <out_dir>"
        )
    devices = resolve_intel_devices(devices_spec=devices_spec, pp=pp)
    layers = (
        parse_layer_counts(layers_spec, len(devices), n_layers)
        if layers_spec
        else plan_intel_pp_layers(n_layers, len(devices))
    )
    zebin_path = Path(zebin).expanduser() if zebin else None
    if zebin_path is not None and not zebin_path.is_file():
        raise ValueError(f"Catalyst-ZE zebin not found: {zebin_path}")
    if assistant_dir is not None:
        asst_path = Path(assistant_dir).expanduser()
        if not asst_path.is_dir():
            raise ValueError(f"Intel Catalyst-ZE assistant directory not found: {asst_path}")
    else:
        candidate_asst = model_dir / "assistant"
        asst_path = candidate_asst if candidate_asst.is_dir() else None
    argv = build_annul_serve_argv(
        binary=bin_path,
        model_dir=model_dir,
        devices=devices,
        layers=layers,
        n_layers=n_layers,
        zebin=zebin_path,
        assistant_dir=asst_path,
        dflash=dflash,
        dflash_n_draft=dflash_n_draft,
        host=host,
        port=port,
        model_id=model_id,
        context=context,
        slots=slots,
        kv_quant=kv_quant,
    )
    env = os.environ.copy()
    env.setdefault("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1")
    print(f"Intel Catalyst-ZE PP={len(devices)} devices={devices} layers={layers}", file=sys.stderr, flush=True)
    proc = subprocess.Popen(argv, env=env)

    def _forward(signum: int, _frame: object) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    prev_term = signal.signal(signal.SIGTERM, _forward)
    prev_int = signal.signal(signal.SIGINT, _forward)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
