"""Stage a ROCm payload built from tiny ELF stand-ins and check the wheel made from it, end to end."""

import json
import platform
import re
import runpy
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = "muse_glimmer_batching_worker"
RUNTIME = ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5")

pytestmark = pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")


def gcc(*args):
    subprocess.run(["gcc", *map(str, args)], check=True)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    for tool in ("gcc", "patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    rocm = runpy.run_path(str(ROOT / "packaging/rocm.py"))
    (tmp_path / "base.c").write_text("int base(void) { return 42; }\n")
    (tmp_path / "module.c").write_text("int base(void); int module(void) { return base(); }\n")
    # The HIP module calls into each runtime library, so linkers that drop unused libraries keep them.
    calls = " + ".join(f"runtime{index}()" for index in range(len(RUNTIME)))
    (tmp_path / "hip.c").write_text(
        "int base(void); " + " ".join(f"int runtime{index}(void);" for index in range(len(RUNTIME)))
        + f" int module(void) {{ return base() + {calls}; }}\n"
    )
    (tmp_path / "worker.c").write_text("int base(void); int main(void) { return base() != 42; }\n")
    # The ROCm runtime comes from the system or AMD's wheels, never from the payload.
    system = tmp_path / "rocm/lib"
    system.mkdir(parents=True)
    for index, soname in enumerate(RUNTIME):
        (tmp_path / f"runtime{index}.c").write_text(f"int runtime{index}(void) {{ return 0; }}\n")
        gcc("-shared", "-fPIC", tmp_path / f"runtime{index}.c", f"-Wl,-soname,{soname}", "-o", system / soname)
    # ExecuTorch's flat DL payload: the worker, ggml's base, a CPU variant and the HIP backend.
    build = tmp_path / "build"
    payload = build / "examples/models/muse-glimmer-rocm"
    payload.mkdir(parents=True)
    gcc("-shared", "-fPIC", tmp_path / "base.c", "-Wl,-soname,libggml-base.so", "-o", payload / "libggml-base.so")
    link = [f"-L{payload}", "-lggml-base", "-Wl,-rpath,$ORIGIN"]
    gcc("-shared", "-fPIC", tmp_path / "module.c", *link, "-o", payload / "libggml-cpu-x64.so")
    gcc("-shared", "-fPIC", tmp_path / "hip.c", *link, f"-L{system}",
        *(f"-l:{soname}" for soname in RUNTIME), "-o", payload / "libggml-hip.so")
    gcc(tmp_path / "worker.c", *link, "-o", payload / WORKER)
    (payload / "payload.json").write_text(json.dumps({
        "repository": "https://example.invalid/executorch.git", "revision": "a" * 40,
        "rocm_version": rocm["ROCM_VERSION"], "gpu_targets": "gfx942", "ggml_backend_dl": True,
    }))
    for name in rocm["PAYLOAD_LICENSES"]:
        (payload / "licenses" / name).mkdir(parents=True)
        (payload / "licenses" / name / "LICENSE").write_text(f"{name} license\n")
    stb = tmp_path / "stb"
    stb.mkdir()
    (stb / "LICENSE").write_text("stb license\n")
    # The ExecuTorch source: every licensed root and the serving sources stage vendors.
    source = tmp_path / "source"
    (source / "examples/llm_server/python").mkdir(parents=True)
    (source / "examples/llm_server/python/server.py").write_text("READY = True\n")
    (source / "LICENSE").write_text("executorch license\n")
    for relative in rocm["LICENSE_ROOTS"]:
        (source / relative).mkdir(parents=True, exist_ok=True)
        (source / relative / "LICENSE").write_text(f"{relative} license\n")
    package = tmp_path / "package/muse_inference"
    package.mkdir(parents=True)
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "rocm")
    monkeypatch.setenv("MUSE_INFERENCE_EXECUTORCH_SOURCE", str(source))
    monkeypatch.setenv("MUSE_INFERENCE_STB_INCLUDE_DIR", str(stb))
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))["stage"]
    monkeypatch.setitem(stage.__globals__, "PACKAGE", package)
    stage(source, payload)
    return package, rocm


def test_a_rocm_payload_stages_its_modules_and_leaves_the_runtime_on_the_system(staged):
    package, rocm = staged
    native = package / "_native"
    assert sorted(path.name for path in native.iterdir()) == sorted(
        [WORKER, "libggml-base.so", "libggml-cpu-x64.so", "libggml-hip.so", "THIRD_PARTY_NOTICES"]
    )
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    system = linux["rocm_runtime_libraries"](rocm["ROCM_VERSION"]) | linux["CXX_RUNTIME_LIBRARIES"]
    for name in (WORKER, "libggml-base.so", "libggml-cpu-x64.so", "libggml-hip.so"):
        linux["check_elf"](native / name, bundled=True, system=system)
    assert set(linux["needed"](native / "libggml-hip.so")) >= set(RUNTIME)
    provenance = json.loads((package / "_vendor/provenance.json").read_text())
    assert provenance == {"repository": "https://example.invalid/executorch.git", "revision": "a" * 40,
                          "backend": "rocm", "rocm_version": rocm["ROCM_VERSION"], "gpu_targets": "gfx942",
                          "ggml_backend_dl": True}
    notices = (native / "THIRD_PARTY_NOTICES").read_text()
    covered = {header.rsplit("/", 1)[0] for header in re.findall(r"^--- (.+) ---$", notices, re.MULTILINE)}
    assert covered == {*rocm["LICENSE_ROOTS"], *rocm["PAYLOAD_LICENSES"], "stb"}


def wheel_from(package: Path, directory: Path, *, version_suffix: str = "+rocm10.0") -> Path:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    tag = "py3-none-manylinux_2_34_x86_64"
    wheel = directory / f"muse_inference-{version}+rocm10.0-{tag}.whl"
    dist_info = f"muse_inference-{version}+rocm10.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(f"muse_inference/{path.relative_to(package)}")
                info.external_attr = (0o755 if path.name == WORKER else 0o644) << 16
                archive.writestr(info, path.read_bytes())
        archive.writestr("muse_inference/_vendor/glimmer/serve_batching.py", "def _parse_args(argv=None): ...\n")
        for name in ("default_config.toml", "models.yaml"):
            archive.write(ROOT / name, f"muse_inference/{name}")
        for path in sorted((ROOT / "tokenizers").glob("*/*")):
            archive.write(path, f"muse_inference/{path.relative_to(ROOT)}")
        archive.writestr(f"{dist_info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n")
        archive.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: muse-inference\nVersion: {version}{version_suffix}\n")
    return wheel


def test_the_staged_rocm_wheel_passes_the_wheel_check(staged, tmp_path):
    package, _ = staged
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    check(wheel_from(package, tmp_path))


@pytest.mark.parametrize(("damage", "error"), [
    ("bundled runtime", "System runtime libraries must not ship in the wheel: libamdhip64.so.7"),
    ("no hip module", "runtime-loaded ggml modules: libggml-hip.so"),
    ("missing notice", "notices differ from its contents: missing .'libzip'."),
    ("foreign runpath", "must use only [$]ORIGIN"),
    ("plain version", "Wheel metadata and release version disagree"),
])
def test_the_wheel_check_refuses_a_damaged_rocm_wheel(staged, tmp_path, damage, error):
    package, _ = staged
    native = package / "_native"
    suffix = "+rocm10.0"
    if damage == "bundled runtime":
        shutil.copy2(tmp_path / "rocm/lib/libamdhip64.so.7", native / "libamdhip64.so.7")
    elif damage == "no hip module":
        (native / "libggml-hip.so").unlink()
    elif damage == "missing notice":
        notices = (native / "THIRD_PARTY_NOTICES").read_text()
        (native / "THIRD_PARTY_NOTICES").write_text(re.sub(r"--- libzip/LICENSE ---\n\nlibzip license\n", "", notices))
    elif damage == "foreign runpath":
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN:/opt/rocm/lib", str(native / WORKER)], check=True)
    else:
        suffix = ""
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_wheel"]
    with pytest.raises(ValueError, match=error):
        check(wheel_from(package, tmp_path, version_suffix=suffix))
