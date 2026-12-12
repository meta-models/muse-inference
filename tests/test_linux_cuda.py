"""Check Linux serving options and a relocated native payload without a GPU."""

import os
import platform
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest
from muse_inference import runtime
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_cuda_compiler_rejects_mixed_toolkits_and_accepts_aliases(tmp_path, monkeypatch):
    select = runpy.run_path(str(ROOT / "packaging/build_native.py"))["cuda_compiler"]
    toolkit = tmp_path / "cuda-13.2"
    nvcc = toolkit / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.2, V13.2.86'\n")
    nvcc.chmod(0o755)
    other = tmp_path / "cuda-12.8/bin/nvcc"
    other.parent.mkdir(parents=True)
    other.touch(mode=0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("CUDACXX", str(other))
    with pytest.raises(RuntimeError, match="conflicts"):
        select()
    alias = tmp_path / "current-nvcc"
    alias.symlink_to(nvcc)
    monkeypatch.setenv("CUDACXX", f"{alias} --allow-unsupported-compiler")
    assert select()[:2] == (nvcc, "--allow-unsupported-compiler")
    monkeypatch.delenv("CUDA_HOME")
    assert select()[:2] == (nvcc, "--allow-unsupported-compiler")


def test_linux_solo_loads_the_cuda_data_file(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "solo.pte"
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.write_bytes(b"data")
    settings = load_settings({})
    assert settings.dflash is False
    options = runtime.server_options(model, settings)
    assert options[options.index("--backend") + 1] == "cuda"
    assert options[options.index("--data-path") + 1] == str(data)
    assert "--dflash" not in options
    data.unlink()
    with pytest.raises(ValueError, match="CUDA export data missing"):
        runtime.server_options(model, settings)


def test_macos_keeps_mlx_and_dflash_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = runtime.server_options(tmp_path / "model.pte", load_settings({}))
    assert options[options.index("--backend") + 1] == "mlx"
    assert "--data-path" not in options
    assert "--dflash" in options


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_ldd_missing_symbol_version_is_an_error_at_exit_zero(monkeypatch, stream):
    result = subprocess.CompletedProcess(["ldd"], 0, stdout="", stderr="")
    setattr(result, stream, "worker: libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by worker)\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)
    dependencies = runpy.run_path(str(ROOT / "packaging/linux.py"))["dependencies"]
    with pytest.raises(ValueError, match="GLIBCXX_3.4.30"):
        dependencies(Path("worker"))


@pytest.mark.parametrize(("name", "variant"), [
    ("libggml-cpu-haswell.so", True), ("libggml-cpu-x64.so", True), ("libggml-hip.so", False),
    ("libggml-base.so.1", False), ("muse_glimmer_batching_worker", False), ("libggml-cpu.so", False),
])
def test_only_ggml_cpu_variants_may_exceed_the_cpu_baseline(name, variant):
    assert runpy.run_path(str(ROOT / "packaging/linux.py"))["cpu_variant"](Path(name)) is variant


def test_rocm_runtime_library_names_follow_the_release_line():
    names = runpy.run_path(str(ROOT / "packaging/linux.py"))["rocm_runtime_libraries"]
    assert names("6.4") == {"libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"}
    assert names("7.0") == names("10.0") == {"libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"}


def fake_elf(monkeypatch, needed, ldd, stderr=""):
    dynamic = "".join(f" 0x0000000000000001 (NEEDED)             Shared library: [{name}]\n" for name in needed)
    monkeypatch.setattr(subprocess, "check_output", lambda argv, **kwargs: dynamic)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(["ldd"], 0, stdout=ldd, stderr=stderr))


def test_rocm_runtime_stays_unbundled_only_when_allowed(monkeypatch):
    stdout = "\tlibamdhip64.so.7 => not found\n\tlibz.so.1 => /native/libz.so.1 (0x00007f0000000000)\n"
    fake_elf(monkeypatch, ["libamdhip64.so.7", "libz.so.1"], stdout)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    with pytest.raises(ValueError, match="Unresolved native dependency: libamdhip64.so.7"):
        linux["dependencies"](Path("worker"), isolated=True)
    allowed = linux["rocm_runtime_libraries"]("10.0")
    assert linux["dependencies"](Path("worker"), isolated=True, system=allowed) == {"libz.so.1": Path("/native/libz.so.1")}


# On a host with ROCm in the loader cache, ldd also lists the ROCm runtime's own dependencies.
ROCM_CLOSURE = """\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f0000000000)
\tlibhsa-runtime64.so.1 => /opt/rocm/lib/libhsa-runtime64.so.1 (0x00007f0000000000)
\tlibamd_comgr.so.3 => /opt/rocm/lib/libamd_comgr.so.3 (0x00007f0000000000)
\tlibhipblaslt.so.1 => /opt/rocm/lib/libhipblaslt.so.1 (0x00007f0000000000)
\tlibdrm_amdgpu.so.1 => /lib64/libdrm_amdgpu.so.1 (0x00007f0000000000)
\tlibggml-base.so.1 => /native/libggml-base.so.1 (0x00007f0000000000)
"""


def test_a_resolved_rocm_runtime_does_not_count_as_the_wheels_own(monkeypatch):
    fake_elf(monkeypatch, ["libamdhip64.so.7", "libggml-base.so.1", "libc.so.6"], ROCM_CLOSURE)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    allowed = linux["rocm_runtime_libraries"]("10.0")
    assert linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=allowed) == {
        "libggml-base.so.1": Path("/native/libggml-base.so.1"),
    }


@pytest.mark.parametrize(("requirer", "raises"), [("/opt/rocm/lib/libhsa-runtime64.so.1", False), ("/native/libggml-hip.so", True)])
def test_symbol_versions_are_checked_for_the_wheels_own_files(monkeypatch, requirer, raises):
    stderr = f"/native/libggml-hip.so: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by {requirer})\n"
    fake_elf(monkeypatch, ["libamdhip64.so.7"], ROCM_CLOSURE, stderr)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))

    def check():
        return linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=linux["rocm_runtime_libraries"]("10.0"))

    if raises:
        with pytest.raises(ValueError, match="GLIBCXX_3.4.32"):
            check()
    else:
        assert check() == {}


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
@pytest.mark.parametrize("isa", [2, 4])
def test_native_payload_enforces_x86_64_v2_baseline(tmp_path, isa):
    for tool in ("gcc", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    source = tmp_path / "worker.c"
    source.write_text("int main(void) { return 0; }\n")
    note = tmp_path / "isa.S"
    note.write_text(
        '.section .note.gnu.property,"a"\n.p2align 3\n'
        '.long 4,16,5\n.asciz "GNU"\n.p2align 3\n'
        f'.long 0xc0008002,4,{isa},0\n'
        '.section .note.GNU-stack,"",@progbits\n'
    )
    binary = tmp_path / "worker"
    subprocess.run(["gcc", str(source), str(note), "-o", str(binary)], check=True)
    check = runpy.run_path(str(ROOT / "packaging/linux.py"))["check_elf"]
    if isa == 2:
        check(binary)
    else:
        with pytest.raises(ValueError, match="exceeds the x86-64-v2 CPU baseline"):
            check(binary)


@pytest.mark.skipif(platform.system() != "Linux", reason="ELF test")
def test_relocated_worker_finds_its_bundled_library(tmp_path, monkeypatch):
    for tool in ("gcc", "patchelf", "readelf", "ldd"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} required for native packaging test")
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "library.c").write_text("int answer(void) { return 42; }\n")
    (sources / "worker.c").write_text(
        "int answer(void); int main(void) { return answer() != 42; }\n"
    )
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            str(sources / "library.c"),
            "-Wl,-soname,libfixture.so",
            "-o",
            str(sources / "libfixture.so"),
        ],
        check=True,
    )
    worker = sources / "worker"
    subprocess.run(
        [
            "gcc",
            str(sources / "worker.c"),
            f"-L{sources}",
            "-lfixture",
            f"-Wl,-rpath,{sources}",
            "-o",
            str(worker),
        ],
        check=True,
    )
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    native = tmp_path / "native"
    linux["bundle"](worker, native)
    assert (native / "libfixture.so").is_file()
    shutil.rmtree(sources)
    relocated = tmp_path / "installed/package/_native"
    relocated.parent.mkdir(parents=True)
    native.rename(relocated)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    linux["check_elf"](relocated / "worker", bundled=True)
    subprocess.run([str(relocated / "worker")], env=dict(os.environ, PATH=""), check=True)
    (relocated / "libfixture.so").unlink()
    with pytest.raises(ValueError, match="Unresolved native dependency"):
        linux["check_elf"](relocated / "worker", bundled=True)


def test_a_bundled_provider_too_old_for_a_system_library_is_an_error(monkeypatch):
    # The loader gives the system library our bundled copy, so its missing version fails the load.
    stderr = ("/native/libggml-hip.so: /native/libstdc++.so.6: version `GLIBCXX_3.4.32' not found "
              "(required by /opt/rocm/lib/libamdhip64.so.7)\n")
    fake_elf(monkeypatch, ["libamdhip64.so.7"], ROCM_CLOSURE, stderr)
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    with pytest.raises(ValueError, match="GLIBCXX_3.4.32"):
        linux["dependencies"](Path("/native/libggml-hip.so"), isolated=True, system=linux["rocm_runtime_libraries"]("10.0"))


def test_readelf_runs_in_the_c_locale(monkeypatch):
    calls = []

    def fake(argv, **kwargs):
        calls.append((argv[0], kwargs.get("env", {}).get("LC_ALL")))
        return " 0x0000000000000001 (NEEDED)             Shared library: [libz.so.1]\n" if "-d" in argv else "GLIBCXX_3.4.30"

    monkeypatch.setattr(subprocess, "check_output", fake)
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    linux = runpy.run_path(str(ROOT / "packaging/linux.py"))
    assert linux["needed"](Path("/native/worker")) == ["libz.so.1"]
    linux["provides_cxx_runtime"](Path("/native/libstdc++.so.6"))
    assert calls == [("readelf", "C"), ("readelf", "C")]


def test_system_runtime_libraries_must_not_ship_in_the_wheel(tmp_path):
    check = runpy.run_path(str(ROOT / "packaging/check_wheel.py"))["check_unbundled"]
    allowed = runpy.run_path(str(ROOT / "packaging/linux.py"))["rocm_runtime_libraries"]("10.0")
    (tmp_path / "libggml-base.so.1").write_bytes(b"")
    check(tmp_path, allowed)
    (tmp_path / "libamdhip64.so.7").write_bytes(b"")
    with pytest.raises(ValueError, match="must not ship in the wheel: libamdhip64.so.7"):
        check(tmp_path, allowed)
