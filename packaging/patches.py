# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Apply curated backend source patches to a disposable build snapshot."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

PATCHES_ROOT = Path(__file__).resolve().parent / "patches"

# Maps each build backend to (patch subdir under PATCHES_ROOT, target subdir in snapshot).
PATCH_TARGETS: dict[str, tuple[tuple[str, str], ...]] = {
    "apple": (("apple", "."),),
    "cuda": (("cuda", "."),),
    "rocm": (("rocm", "."), ("rocm/llama.cpp", "backends/native/third-party/llama.cpp")),
}


def discover_patches(
    backend: str, patches_root: Path = PATCHES_ROOT
) -> list[tuple[Path, Path]]:
    """Return ordered (relative_target_dir, patch_path) pairs for a backend."""
    if backend not in PATCH_TARGETS:
        expected = ", ".join(sorted(PATCH_TARGETS))
        raise ValueError(f"Unknown patch backend {backend!r}; expected one of {expected}")
    entries: list[tuple[Path, Path]] = []
    for subdir, target in PATCH_TARGETS[backend]:
        directory = patches_root / subdir
        if not directory.is_dir():
            continue
        for patch in sorted(directory.glob("*.patch")):
            if patch.is_file():
                entries.append((Path(target), patch))
    return entries


def relative_patch_names(backend: str, patches_root: Path = PATCHES_ROOT) -> list[str]:
    """Return POSIX paths relative to patches_root for a backend's ordered patches."""
    return [
        patch.relative_to(patches_root).as_posix()
        for _, patch in discover_patches(backend, patches_root=patches_root)
    ]


def patches_hash(backend: str, patches_root: Path = PATCHES_ROOT) -> str:
    """Return a deterministic SHA-256 hex digest covering a backend's patches."""
    digest = hashlib.sha256()
    digest.update(f"backend:{len(backend)}:{backend}".encode("utf-8"))
    for target, patch in discover_patches(backend, patches_root=patches_root):
        relative = patch.relative_to(patches_root).as_posix()
        for part in (target.as_posix().encode("utf-8"), relative.encode("utf-8"), patch.read_bytes()):
            digest.update(f"{len(part)}:".encode("ascii") + part)
    return digest.hexdigest()


def apply_patches(
    snapshot: Path, backend: str, patches_root: Path = PATCHES_ROOT
) -> list[Path]:
    """Apply backend patches sequentially inside a disposable ExecuTorch snapshot."""
    applied: list[Path] = []
    for relative_target, patch in discover_patches(backend, patches_root=patches_root):
        target_dir = (snapshot / relative_target).resolve()
        if not target_dir.is_dir():
            raise FileNotFoundError(
                f"Patch target directory missing for {patch.name}: {target_dir}"
            )
        # Keep git apply isolated from any enclosing repository or ambient git env vars.
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(target_dir.parent))
        env.pop("GIT_DIR", None)
        env.pop("GIT_WORK_TREE", None)
        argv = ["git", "apply", "--whitespace=nowarn", str(patch.resolve())]
        print(f"+ (cwd={target_dir}) " + " ".join(argv), flush=True)
        subprocess.run(argv, cwd=target_dir, env=env, check=True)
        applied.append(patch)
    return applied
