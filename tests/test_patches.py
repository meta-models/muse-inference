# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for curated backend snapshot patches."""

from __future__ import annotations

import json
import platform
import re
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCHES = runpy.run_path(str(ROOT / "packaging/patches.py"))


def _write_patch(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def _make_sample_patch(filename: str, old: str, new: str) -> str:
    return (
        "# Sample patch description\n"
        f"diff --git a/{filename} b/{filename}\n"
        f"--- a/{filename}\n"
        f"+++ b/{filename}\n"
        "@@ -1 +1 @@\n"
        f"-{old}\n"
        f"+{new}\n"
    )


def test_discover_patches_orders_entries_and_rejects_unknown_backend(tmp_path):
    p1 = _write_patch(tmp_path / "rocm/0001-root.patch", "a")
    p2 = _write_patch(tmp_path / "rocm/llama.cpp/0002-second.patch", "b")
    p3 = _write_patch(tmp_path / "rocm/llama.cpp/0001-first.patch", "c")
    _write_patch(tmp_path / "rocm/llama.cpp/ignored.txt", "d")

    entries = PATCHES["discover_patches"]("rocm", patches_root=tmp_path)
    assert entries == [
        (Path("."), p1),
        (Path("backends/native/third-party/llama.cpp"), p3),
        (Path("backends/native/third-party/llama.cpp"), p2),
    ]
    assert PATCHES["relative_patch_names"]("rocm", patches_root=tmp_path) == [
        "rocm/0001-root.patch",
        "rocm/llama.cpp/0001-first.patch",
        "rocm/llama.cpp/0002-second.patch",
    ]
    assert PATCHES["discover_patches"]("cuda", patches_root=tmp_path) == []
    with pytest.raises(ValueError, match="Unknown patch backend"):
        PATCHES["discover_patches"]("vulkan", patches_root=tmp_path)


def test_patches_hash_is_deterministic_and_sensitive_to_changes(tmp_path):
    empty_apple = PATCHES["patches_hash"]("apple", patches_root=tmp_path)
    empty_cuda = PATCHES["patches_hash"]("cuda", patches_root=tmp_path)
    assert empty_apple == PATCHES["patches_hash"]("apple", patches_root=tmp_path)
    assert empty_apple != empty_cuda

    patch = _write_patch(
        tmp_path / "apple/0001-test.patch", _make_sample_patch("a.txt", "old", "new")
    )
    h1 = PATCHES["patches_hash"]("apple", patches_root=tmp_path)
    assert h1 == PATCHES["patches_hash"]("apple", patches_root=tmp_path)
    assert h1 != empty_apple

    patch.write_text(_make_sample_patch("a.txt", "old", "newer"), encoding="utf-8")
    h2 = PATCHES["patches_hash"]("apple", patches_root=tmp_path)
    assert h2 != h1

    renamed = patch.with_name("0002-test.patch")
    patch.rename(renamed)
    assert PATCHES["patches_hash"]("apple", patches_root=tmp_path) != h2


def test_apply_patches_in_non_git_snapshot_nested_repo_and_ambient_git_env(tmp_path, monkeypatch):
    patches_root = tmp_path / "patches"
    _write_patch(
        patches_root / "apple/0001-first.patch", _make_sample_patch("sample.txt", "alpha", "beta")
    )
    _write_patch(
        patches_root / "apple/0002-second.patch", _make_sample_patch("sample.txt", "beta", "gamma")
    )

    # Standalone non-git directory.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "sample.txt").write_text("alpha\n", encoding="utf-8")
    applied = PATCHES["apply_patches"](snapshot, "apple", patches_root=patches_root)
    assert [p.name for p in applied] == ["0001-first.patch", "0002-second.patch"]
    assert (snapshot / "sample.txt").read_text(encoding="utf-8") == "gamma\n"

    # Snapshot nested inside an unrelated git repository with ambient GIT_DIR/GIT_WORK_TREE.
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "-C", str(outer), "init", "-q"], check=True)
    monkeypatch.setenv("GIT_DIR", str(outer / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(outer))
    nested = outer / "cache/sources/executorch"
    nested.mkdir(parents=True)
    (nested / "sample.txt").write_text("alpha\n", encoding="utf-8")
    PATCHES["apply_patches"](nested, "apple", patches_root=patches_root)
    assert (nested / "sample.txt").read_text(encoding="utf-8") == "gamma\n"

    # Missing target subdirectory fails clearly.
    _write_patch(
        patches_root / "rocm/llama.cpp/0001-target.patch",
        _make_sample_patch("mmq.cu", "x", "y"),
    )
    with pytest.raises(FileNotFoundError, match="Patch target directory missing"):
        PATCHES["apply_patches"](snapshot, "rocm", patches_root=patches_root)


def test_rocm_provenance_records_patches_only_when_present(tmp_path):
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))
    for name in ("libggml-cpu-x64.so", "libggml-hip.so"):
        (tmp_path / name).write_bytes(b"module")
    for name in ("libzip", "stb", "zlib"):
        (tmp_path / "licenses" / name).mkdir(parents=True)
        (tmp_path / "licenses" / name / "LICENSE").write_text(name, encoding="utf-8")
    base_payload = {
        "repository": "https://example.invalid/executorch.git",
        "revision": "c" * 40,
        "rocm_version": "10.0",
        "gpu_targets": "gfx942",
        "ggml_backend_dl": True,
    }
    (tmp_path / "payload.json").write_text(json.dumps(base_payload), encoding="utf-8")
    plain = stage["rocm_provenance"](tmp_path)
    assert "patches" not in plain and "patches_hash" not in plain

    patched_payload = {
        **base_payload,
        "patches": ["rocm/llama.cpp/0001-test.patch"],
        "patches_hash": "a" * 64,
    }
    (tmp_path / "payload.json").write_text(json.dumps(patched_payload), encoding="utf-8")
    recorded = stage["rocm_provenance"](tmp_path)
    assert recorded["patches"] == ["rocm/llama.cpp/0001-test.patch"]
    assert recorded["patches_hash"] == "a" * 64


def test_stage_records_patches_provenance_only_when_non_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))
    source = tmp_path / "source"
    (source / "examples/llm_server/python").mkdir(parents=True)
    (source / "examples/llm_server/python/server.py").write_text("READY = True\n", encoding="utf-8")
    (source / "LICENSE").write_text("fixture license\n", encoding="utf-8")
    build = tmp_path / "build"
    worker = build / "examples/models/worker"
    worker.mkdir(parents=True)
    for name in ("muse_glimmer_batching_worker", "mlx.metallib"):
        (worker / name).write_bytes(b"artifact")
    for license_dir in (
        build / "_deps/stb-src",
        build / "executorch/backends/mlx/mlx/_deps/fmt-src",
        source / "extension/llm/tokenizers/third-party/abseil-cpp",
        source / "extension/llm/tokenizers/third-party/sentencepiece",
        source / "extension/llm/tokenizers/third-party/re2",
        source / "extension/llm/tokenizers/third-party/pcre2",
    ):
        license_dir.mkdir(parents=True)
        (license_dir / "LICENSE").write_text("dep license\n", encoding="utf-8")
    monkeypatch.setattr(
        runpy,
        "run_path",
        lambda _: {
            "source_metadata": lambda: {"revision": "a" * 40},
            "validate_checkout": lambda *args, **kwargs: None,
            "MLX_SUBMODULES": [],
        },
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **kwargs: "arm64\n" if args[0] == "lipo" else "worker:\n",
    )

    unpatched_pkg = tmp_path / "unpatched"
    unpatched_pkg.mkdir()
    stage["_stage"](source, worker, unpatched_pkg, editable=False)
    unpatched = json.loads((unpatched_pkg / "_vendor/provenance.json").read_text(encoding="utf-8"))
    assert "patches" not in unpatched and "patches_hash" not in unpatched

    patched_pkg = tmp_path / "patched"
    patched_pkg.mkdir()
    stage["_stage"](
        source,
        worker,
        patched_pkg,
        editable=False,
        applied_patches=["apple/0001-test.patch"],
        patches_hash="b" * 64,
    )
    patched = json.loads((patched_pkg / "_vendor/provenance.json").read_text(encoding="utf-8"))
    assert patched["patches"] == ["apple/0001-test.patch"]
    assert patched["patches_hash"] == "b" * 64


def test_manifest_and_build_native_wire_patches():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include packaging/patches *.patch" in manifest
    build_native = (ROOT / "packaging/build_native.py").read_text(encoding="utf-8")
    assert "patches_hash" in build_native
    assert "apply_patches" in build_native
    assert "applied_patches" in build_native


def test_shipped_patches_are_well_formed():
    patches_root = ROOT / "packaging/patches"
    if not patches_root.is_dir():
        pytest.skip("No backend patches on this branch")
    shipped = sorted(patches_root.rglob("*.patch"))
    assert shipped, "Expected at least one .patch file under packaging/patches"
    mail_header = re.compile(r"^(From |From:|Date:|Subject:)", re.MULTILINE)
    for patch in shipped:
        text = patch.read_text(encoding="utf-8")
        assert not mail_header.search(text), f"Strip mail headers from {patch}"
        assert "diff --git " in text, f"Missing unified diff header in {patch}"
        assert "\n+++ " in text, f"Missing +++ header in {patch}"
        assert "\n--- " in text, f"Missing --- header in {patch}"
        assert "\n@@ " in text, f"Missing hunk header in {patch}"


def test_shipped_patches_apply_cleanly_to_pinned_sources(tmp_path):
    executorch = ROOT / "third-party/executorch"
    if not (executorch / ".git").exists():
        pytest.skip("third-party/executorch submodule not initialized")
    meta = runpy.run_path(str(ROOT / "packaging/source.py"))["source_metadata"]()
    revision = meta["revision"]
    for backend in sorted(PATCHES["PATCH_TARGETS"]):
        entries = PATCHES["discover_patches"](backend)
        if not entries:
            continue
        snapshot = tmp_path / backend
        for target, patch in entries:
            base_repo = executorch if target == Path(".") else executorch / target
            if not (base_repo / ".git").exists():
                pytest.skip(f"Target repository not initialized: {base_repo}")
            if target == Path("."):
                ref = revision
            else:
                ls_tree = subprocess.run(
                    ["git", "-C", str(executorch), "ls-tree", revision, target.as_posix()],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                parts = ls_tree.split()
                if len(parts) < 3 or parts[0] != "160000":
                    pytest.skip(f"Submodule gitlink unavailable for {target} at {revision}")
                ref = parts[2]
                has_obj = subprocess.run(
                    ["git", "-C", str(base_repo), "cat-file", "-e", f"{ref}^{{commit}}"],
                    capture_output=True,
                )
                if has_obj.returncode != 0:
                    pytest.skip(f"Pinned commit {ref} not present in {base_repo}")
            touched = re.findall(
                r"^diff --git a/(.+?) b/", patch.read_text(encoding="utf-8"), re.MULTILINE
            )
            out_dir = snapshot / target
            out_dir.mkdir(parents=True, exist_ok=True)
            for rel in touched:
                if (out_dir / rel).exists():
                    continue
                exists = subprocess.run(
                    ["git", "-C", str(base_repo), "cat-file", "-e", f"{ref}:{rel}"],
                    capture_output=True,
                )
                if exists.returncode != 0:
                    continue
                dest = out_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(
                    subprocess.check_output(["git", "-C", str(base_repo), "show", f"{ref}:{rel}"])
                )
        PATCHES["apply_patches"](snapshot, backend)
