"""Build the ROCm worker from the ExecuTorch submodule, checked without a ROCm toolchain."""

import json
import platform
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def build():
    return runpy.run_path(str(ROOT / "packaging/build_native.py"))


@pytest.fixture
def rocm(tmp_path, monkeypatch):
    """A fake ROCm 10.0 tree with HIP clang, its version header and clang's builtins."""
    root = tmp_path / "rocm"
    for path in ("llvm/bin/clang++", "llvm/bin/clang"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("#!/bin/sh\n")
        (root / path).chmod(0o755)
    # ROCm 10.0 ships HIP 7.15: the ROCm version comes from rocm-core.
    (root / "include/hip").mkdir(parents=True)
    (root / "include/hip/hip_version.h").write_text("#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 15\n")
    (root / "include/rocm-core").mkdir(parents=True)
    (root / "include/rocm-core/rocm_version.h").write_text(
        "#define ROCM_VERSION_MAJOR   10\n#define ROCM_VERSION_MINOR   0\n#define ROCM_VERSION_PATCH   0\n"
    )
    builtins = root / "llvm/lib/clang/23/lib/linux/libclang_rt.builtins-x86_64.a"
    builtins.parent.mkdir(parents=True)
    builtins.write_bytes(b"!<arch>\n")
    for name in ("ROCM_PATH", "HIP_PATH", "MUSE_INFERENCE_GPU_TARGETS", "MUSE_INFERENCE_HOST_COMPILER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ROCM_PATH", str(root))
    return root


@pytest.fixture
def libzip(tmp_path, monkeypatch):
    package = tmp_path / "libzip/lib64/cmake/libzip"
    package.mkdir(parents=True)
    (package / "libzip-config.cmake").write_text("")
    (package.parents[1] / "libzip.a").write_bytes(b"!<arch>\n")
    monkeypatch.setenv("MUSE_INFERENCE_LIBZIP_DIR", str(package))
    return package


def test_toolchain_reads_the_rocm_root(build, rocm):
    toolchain = build["rocm_toolchain"]()
    targets = runpy.run_path(str(ROOT / "packaging/rocm.py"))["GPU_TARGETS"]
    assert toolchain["root"] == rocm.resolve() and toolchain["clang"] == rocm.resolve() / "llvm/bin/clang++"
    assert toolchain["version"] == "10.0" and toolchain["targets"] == targets and toolchain["flags"] == "--offload-compress"
    assert len(targets.split(";")) == 23 and "gfx942" in targets.split(";")
    assert toolchain["builtins"].name == "libclang_rt.builtins-x86_64.a"


@pytest.mark.parametrize(("damage", "error"), [
    ("unset", "Set ROCM_PATH"),
    ("hip conflict", "HIP_PATH=.* conflicts with ROCM_PATH"),
    ("no clang", "HIP compiler not found"),
    ("no header", "ROCm's version header not found"),
    ("rocm 6.4", "requires ROCm 10.0; .* is ROCm 6.4"),
    ("bad targets", "must be a ;-separated gfx list"),
])
def test_toolchain_refuses_the_wrong_rocm(build, rocm, tmp_path, monkeypatch, damage, error):
    if damage == "unset":
        monkeypatch.delenv("ROCM_PATH")
    elif damage == "hip conflict":
        monkeypatch.setenv("HIP_PATH", str(tmp_path))
    elif damage == "no clang":
        (rocm / "llvm/bin/clang++").unlink()
    elif damage == "no header":
        (rocm / "include/rocm-core/rocm_version.h").unlink()
    elif damage == "rocm 6.4":
        (rocm / "include/rocm-core/rocm_version.h").write_text("#define ROCM_VERSION_MAJOR 6\n#define ROCM_VERSION_MINOR 4\n")
    else:
        monkeypatch.setenv("MUSE_INFERENCE_GPU_TARGETS", "gfx942,gfx950")
    with pytest.raises(RuntimeError, match=error):
        build["rocm_toolchain"]()


def test_targets_can_be_narrowed(build, rocm, monkeypatch):
    monkeypatch.setenv("MUSE_INFERENCE_GPU_TARGETS", "gfx942")
    assert build["rocm_toolchain"]()["targets"] == "gfx942"


@pytest.mark.parametrize(("damage", "error"), [
    (None, None),
    ("unset", "Set MUSE_INFERENCE_LIBZIP_DIR"),
    ("no package", "No libzip CMake package"),
    ("shared", "must be a static build only"),
    ("no archive", "must be a static build only"),
])
def test_libzip_must_be_a_static_package(build, libzip, monkeypatch, damage, error):
    if damage == "unset":
        monkeypatch.delenv("MUSE_INFERENCE_LIBZIP_DIR")
    elif damage == "no package":
        (libzip / "libzip-config.cmake").unlink()
    elif damage == "shared":
        (libzip.parents[1] / "libzip.so.5").write_bytes(b"")
    elif damage == "no archive":
        (libzip.parents[1] / "libzip.a").unlink()
    if error:
        with pytest.raises(RuntimeError, match=error):
            build["rocm_libzip"]()
    else:
        assert build["rocm_libzip"]() == libzip.resolve()


def test_licenses_come_from_named_files(build, tmp_path, monkeypatch):
    for name in ("LIBZIP", "ZLIB"):
        monkeypatch.delenv(f"MUSE_INFERENCE_{name}_LICENSE", raising=False)
    with pytest.raises(RuntimeError, match="Set MUSE_INFERENCE_LIBZIP_LICENSE"):
        build["rocm_licenses"]()
    for name in ("libzip", "zlib"):
        (tmp_path / name).write_text(name)
        monkeypatch.setenv(f"MUSE_INFERENCE_{name.upper()}_LICENSE", str(tmp_path / name))
    assert build["rocm_licenses"]() == {"libzip": tmp_path / "libzip", "zlib": tmp_path / "zlib"}


@pytest.mark.parametrize("host", ["", "rocm-clang"])
def test_options_build_runtime_loaded_cpu_and_hip_backends(build, rocm, libzip, tmp_path, monkeypatch, host):
    if host:
        monkeypatch.setenv("MUSE_INFERENCE_HOST_COMPILER", host)
    toolchain = build["rocm_toolchain"]()
    options = build["rocm_options"](toolchain, build["rocm_libzip"](), tmp_path / "executorch")
    for expected in (
        "-DEXECUTORCH_BUILD_NATIVE=ON", "-DEXECUTORCH_BUILD_NATIVE_GGML=ON", "-DGGML_BACKEND_DL=ON",
        "-DGGML_CPU_ALL_VARIANTS=ON", "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON",
        "-DEXECUTORCH_BUILD_CUDA=OFF", "-DEXECUTORCH_BUILD_MLX=OFF", "-DEXECUTORCH_BUILD_XNNPACK=OFF",
        f"-DGPU_TARGETS={toolchain['targets']}", "-DCMAKE_HIP_FLAGS=--offload-compress",
        f"-DCMAKE_HIP_COMPILER:FILEPATH={toolchain['clang']}", f"-Dlibzip_DIR:PATH={libzip.resolve()}",
        "-DCMAKE_BUILD_RPATH_USE_ORIGIN=OFF",
    ):
        assert expected in options
    clang = [option for option in options if option.startswith(("-DCMAKE_CXX_COMPILER", "-DCMAKE_CXX_STANDARD_LIBRARIES"))]
    assert bool(clang) == bool(host)
    if host:
        assert f"-DCMAKE_CXX_STANDARD_LIBRARIES={toolchain['builtins']}" in options


def test_unknown_host_compiler_is_refused(build, rocm, libzip, tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_INFERENCE_HOST_COMPILER", "gcc")
    with pytest.raises(RuntimeError, match="must be rocm-clang or unset"):
        build["rocm_options"](build["rocm_toolchain"](), build["rocm_libzip"](), tmp_path)


@pytest.fixture
def built(tmp_path):
    """A build tree whose CMake cache names the collected ggml backend modules."""
    tree = tmp_path / "build"
    backends = tree / "executorch/backends/native/runtime/engine/ggml/ggml/backends"
    backends.mkdir(parents=True)
    for name in ("libggml-cpu-x64.so", "libggml-cpu-haswell.so", "libggml-hip.so", "libggml-rpc-unused.txt"):
        (backends / name).write_bytes(name.encode())
    (tree / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nNATIVE_GGML_BACKEND_DIR:INTERNAL={backends}\n")
    worker = tree / "examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"worker")
    licenses = {}
    for name in ("libzip", "zlib"):
        licenses[name] = tmp_path / f"{name}-LICENSE"
        licenses[name].write_text(name)
    return tree, worker, backends, licenses


def test_payload_gathers_the_worker_modules_provenance_and_licenses(build, built):
    tree, worker, _, licenses = built
    metadata = {"repository": "https://example.invalid/executorch.git", "revision": "c" * 40,
                "rocm_version": "10.0", "gpu_targets": "gfx942", "ggml_backend_dl": True}
    payload = tree / "examples/models/muse-glimmer-rocm"
    build["collect_rocm_payload"](tree, worker, payload, metadata, licenses)
    assert sorted(path.name for path in payload.iterdir()) == sorted(
        ["muse_glimmer_batching_worker", "libggml-cpu-haswell.so", "libggml-cpu-x64.so", "libggml-hip.so", "licenses", "payload.json"]
    )
    assert json.loads((payload / "payload.json").read_text()) == metadata
    assert (payload / "licenses/zlib/LICENSE").read_text() == "zlib"
    stage = runpy.run_path(str(ROOT / "packaging/stage.py"))
    assert stage["rocm_provenance"](payload) == {**metadata, "backend": "rocm"}


@pytest.mark.parametrize(("damage", "error"), [
    ("no cache entry", "did not collect its ggml backend modules"),
    ("no hip module", "did not produce libggml-hip.so"),
])
def test_payload_needs_the_collected_modules(build, built, damage, error):
    tree, worker, backends, licenses = built
    if damage == "no cache entry":
        (tree / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
    else:
        (backends / "libggml-hip.so").unlink()
    with pytest.raises(RuntimeError, match=error):
        build["collect_rocm_payload"](tree, worker, tree / "payload", {}, licenses)


def test_local_changes_survive_into_the_provenance(build, built):
    tree, worker, _, licenses = built
    metadata = {"repository": "r", "revision": "c" * 40, "rocm_version": "10.0", "gpu_targets": "gfx942",
                "ggml_backend_dl": True, "local_changes": "abc123"}
    build["collect_rocm_payload"](tree, worker, tree / "payload", metadata, licenses)
    recorded = runpy.run_path(str(ROOT / "packaging/stage.py"))["rocm_provenance"](tree / "payload")
    assert recorded["local_changes"] == "abc123"


def test_rocm_builds_from_the_submodule_unless_a_payload_is_named(build, monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_BACKEND", "rocm")
    monkeypatch.delenv("MUSE_INFERENCE_NATIVE_PAYLOAD", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("HIP_PATH", raising=False)
    # Without a payload the build starts by locating ROCm.
    with pytest.raises(RuntimeError, match="Set ROCM_PATH"):
        build["main"]()
    calls = []
    monkeypatch.setitem(build["main"].__globals__, "package_rocm", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("MUSE_INFERENCE_NATIVE_PAYLOAD", str(tmp_path))
    build["main"]()
    assert calls == [{"editable": False}]


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_install_tree_runpath_is_rewritten_for_the_flat_payload(build, tmp_path):
    for tool in ("gcc", "patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    # ExecuTorch's install tree keeps the worker in bin/ with RUNPATH $ORIGIN/../lib64.
    install = tmp_path / "install"
    (install / "bin").mkdir(parents=True)
    (install / "lib64").mkdir()
    (tmp_path / "library.c").write_text("int answer(void) { return 42; }\n")
    (tmp_path / "worker.c").write_text("int answer(void); int main(void) { return answer() != 42; }\n")
    library = install / "lib64/libggml-fixture.so.1"
    subprocess.run(["gcc", "-shared", "-fPIC", str(tmp_path / "library.c"), "-Wl,-soname,libggml-fixture.so.1",
                    "-o", str(library)], check=True)
    (install / "lib64/libggml-fixture.so").symlink_to(library.name)
    worker = install / "bin/worker"
    subprocess.run(["gcc", str(tmp_path / "worker.c"), f"-L{install / 'lib64'}", "-lggml-fixture",
                    "-Wl,-rpath,$ORIGIN/../lib64", "-o", str(worker)], check=True)
    subprocess.run([str(worker)], check=True)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    # Copied flat without the rewrite, the worker cannot find its libraries.
    flat = tmp_path / "flat"
    flat.mkdir()
    shutil.copy2(worker, flat / "worker")
    shutil.copy2(library, flat / library.name)
    with pytest.raises(ValueError, match="Unresolved native dependency|Unbundled native dependency|only [$]ORIGIN"):
        linux["check_elf"](flat / "worker", bundled=True)
    # bundle() rewrites every RUNPATH to $ORIGIN, so the flat payload loads from its own directory.
    native = tmp_path / "native"
    linux["bundle"](worker, native)
    shutil.rmtree(install)
    assert "[$ORIGIN]" in subprocess.check_output(["readelf", "-d", str(native / "worker")], text=True)
    linux["check_elf"](native / "worker", bundled=True)
    subprocess.run([str(native / "worker")], check=True)
    # Any other RUNPATH entry fails the wheel check.
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN:$ORIGIN/../lib64", str(native / "worker")], check=True)
    with pytest.raises(ValueError, match="must use only [$]ORIGIN"):
        linux["check_elf"](native / "worker", bundled=True)
