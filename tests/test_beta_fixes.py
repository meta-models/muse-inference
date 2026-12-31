# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import platform
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "llm_server": "examples/llm_server/python",
    "glimmer": "examples/models/muse-glimmer/serving",
}


def load_fixes():
    spec = importlib.util.spec_from_file_location("beta_fixes", ROOT / "packaging/beta_fixes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixes_name_their_issue_and_change_the_text():
    fixes = load_fixes().FIXES
    assert fixes
    for (destination, relative), replacements in fixes.items():
        assert destination in SOURCES and not Path(relative).is_absolute()
        for fix, old, new in replacements:
            assert fix.startswith("muse-inference#") and old and old != new


def test_a_fix_replaces_text_that_occurs_exactly_once(monkeypatch):
    beta = load_fixes()
    monkeypatch.setattr(
        beta, "FIXES", {("llm_server", "sub/server.py"): [("muse-inference#0", "A = 1\n", "A = 2\n")]}
    )
    applied = set()
    assert beta.apply("llm_server", Path("sub/server.py"), "A = 1\nB = 1\n", applied) == "A = 2\nB = 1\n"
    assert applied == {"muse-inference#0"}
    # Other files, and the same name under the other destination, stay as they are.
    applied = set()
    assert beta.apply("llm_server", Path("server.py"), "A = 1\n", applied) == "A = 1\n"
    assert beta.apply("glimmer", Path("sub/server.py"), "A = 1\n", applied) == "A = 1\n"
    assert applied == set()


@pytest.mark.parametrize("text", ["B = 1\n", "A = 1\nA = 1\n"])
def test_a_changed_source_stops_instead_of_staging_a_partial_fix(monkeypatch, text):
    beta = load_fixes()
    monkeypatch.setattr(
        beta, "FIXES", {("llm_server", "server.py"): [("muse-inference#0", "A = 1\n", "A = 2\n")]}
    )
    applied = set()
    with pytest.raises(ValueError, match=r"llm_server/server\.py changed; review beta fix muse-inference#0"):
        beta.apply("llm_server", Path("server.py"), text, applied)
    assert applied == set()


@pytest.mark.parametrize("fixed", [True, False])
def test_staging_applies_fixes_and_records_them(tmp_path, monkeypatch, fixed):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))["_stage"]
    beta = load_fixes()
    # The fix reads the pinned text: it runs before the import rewrite.
    old = "from executorch.examples.llm_server.python import schema\nREADY = False\n"
    new = "from executorch.examples.llm_server.python import schema\nREADY = True\n"
    name = "server.py" if fixed else "other.py"
    monkeypatch.setattr(beta, "FIXES", {("llm_server", name): [("muse-inference#0", old, new)]})
    monkeypatch.setitem(stage.__globals__, "_beta_fixes", lambda: beta)
    source = tmp_path / "source"
    files = {
        "LICENSE": "fixture license\n",
        "examples/llm_server/python/server.py": old,
        "examples/llm_server/python/tests/test_server.py": old,
        **{
            f"extension/llm/tokenizers/third-party/{name}/LICENSE": f"{name} license\n"
            for name in ("abseil-cpp", "sentencepiece", "re2", "pcre2")
        },
    }
    for relative, text in files.items():
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).write_text(text)
    build = tmp_path / "build"
    worker = build / "examples/models/worker"
    worker.mkdir(parents=True)
    for artifact in ("muse_glimmer_batching_worker", "mlx.metallib"):
        (worker / artifact).write_bytes(b"artifact")
    for fetched in ("_deps/stb-src", "executorch/backends/mlx/mlx/_deps/fmt-src"):
        (build / fetched).mkdir(parents=True)
        (build / fetched / "LICENSE").write_text("fetched license\n")
    monkeypatch.delenv("MUSE_INFERENCE_STB_INCLUDE_DIR", raising=False)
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
    package = tmp_path / "package"

    assert stage(source, worker, package, editable=False) == "a" * 40

    staged = (package / "_vendor/llm_server/server.py").read_text()
    provenance = json.loads((package / "_vendor/provenance.json").read_text())
    if fixed:
        assert staged == "from muse_inference._vendor.llm_server import schema\nREADY = True\n"
        assert provenance == {"revision": "a" * 40, "beta_fixes": ["muse-inference#0"]}
    else:
        assert staged == "from muse_inference._vendor.llm_server import schema\nREADY = False\n"
        assert provenance == {"revision": "a" * 40}
    # The checkout itself is never edited.
    assert (source / "examples/llm_server/python/server.py").read_text() == old
    assert not (package / "_vendor/llm_server/tests").exists()


def test_every_fix_applies_to_the_pinned_executorch_source():
    source = Path(os.environ.get("MUSE_INFERENCE_EXECUTORCH_SOURCE", ROOT / "third-party/executorch"))
    beta = load_fixes()
    checked = 0
    for (destination, relative), replacements in beta.FIXES.items():
        path = source / SOURCES[destination] / relative
        if not path.is_file():
            continue
        applied = set()
        original = path.read_text(encoding="utf-8")
        fixed = beta.apply(destination, Path(relative), original, applied)
        assert applied == {fix for fix, _, _ in replacements}
        assert fixed != original
        if path.suffix == ".py":
            compile(fixed, str(path), "exec")
        checked += 1
    if not checked:
        pytest.skip("the pinned ExecuTorch source is not checked out")
