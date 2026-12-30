# AMD GPUs (ROCm)

The ROCm build is published on [GitHub Releases](https://github.com/meta-models/muse-inference/releases) only, as the `+rocm10.0` wheel (`muse_inference-<version>+rocm10.0-py3-none-manylinux_2_34_x86_64.whl`). It needs x86-64 Linux with glibc 2.34+, the AMD GPU driver, and the ROCm 10.0 runtime. It has been run on the AMD Instinct MI300X (gfx942) and reported working on AMD Ryzen AI Max+ 395 / Radeon 8060S (Strix Halo, gfx1151, not covered by CI); it also carries untested GPU code for gfx908, gfx90a, gfx950, gfx1010–gfx1012, gfx1030–gfx1036, gfx1100–gfx1103, gfx1150, gfx1152, gfx1200 and gfx1201.

<a id="install"></a>

## Prerequisites

For GPU inference you need an AMD driver and the ROCm 10.0 runtime. If system-wide ROCm 10.0 is already installed, skip the runtime install below. Otherwise, activate the [Quickstart](../README.md#quickstart) environment and download the **10.0.0** wheels for `rocm-sdk-core`, `rocm-sdk-libraries` and `rocm-sdk-device-<arch>` from [AMD’s wheel index](https://stable.repo.amd.com/rocm/whl-next/) into an empty folder. The device package carries the kernels for your GPU (about 1.6 GB for gfx942). From that folder, install the downloaded files without consulting any configured package indexes:

```sh
uv pip install --no-index --no-deps ./rocm_sdk_core-*.whl ./rocm_sdk_libraries-*.whl ./rocm_sdk_device_*.whl
```

For an MI300X or MI325X, use `rocm-sdk-device-gfx942`; for an MI350X or MI355X, use `rocm-sdk-device-gfx950`; for a Radeon RX 7900 XTX, use `rocm-sdk-device-gfx1100`. To find your GPU's architecture, run the following and install a device package for each architecture it prints:

```sh
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do awk '$1 == "gfx_target_version" && $2 { printf "gfx%d%x%x\n", int($2 / 10000), int($2 / 100) % 100, $2 % 100 }' "$f" 2>/dev/null; done | sort -u
```

For example, a Ryzen AI Max+ 395 with Radeon 8060S (Strix Halo) reports `gfx_target_version 110501`. The command above prints `gfx1151`, so use `rocm-sdk-device-gfx1151==10.0.0`. To check GPU execution without silently measuring CPU fallback, pass `--native-device gpu` to `serve`. For single- or low-concurrency decode on Strix Halo UMA, passing `--dflash-n-draft 15` uses the full Glimmer 1.5 DFlash2 block width (measured ~24–30 → 31–55 tok/s on a 128 GB Ryzen AI Max+ 395 vs. the default of 7). Note that DFlash output is not currently reproducible run to run on gfx1151 (both `n_draft=7` and `n_draft=15` drift between identical greedy runs, whereas `--no-dflash` repeats exactly).

## Install the ROCm wheel

The ROCm build is available only from [GitHub Releases](https://github.com/meta-models/muse-inference/releases), not PyPI. Download the `+rocm10.0` wheel into an empty folder and, with your virtual environment active, run from that folder:

```sh
uv pip install ./muse_inference-*+rocm10.0-*.whl
```

For a local `.ptn` export, see [Serve a local model](../README.md#other-setup-options) in the README.

To upgrade, repeat with the newer ROCm wheel rather than installing by package name.

## How serve finds the runtime and chooses the device

The ROCm wheel selects Glimmer 1.5 `native-int4` for AMD GPUs and Linux x86-64 CPUs. The 19.8 GB download includes `model.ptn`, the DFlash2 draft `dflash2.ptn`, and the matching image encoder `vision/vision.ptn`.

```sh
muse-inference pull glimmer
muse-inference serve
```

The selected Glimmer 1.5 `native-int4` export defaults to a 1,048,576-token context and a Q4_1 KV cache. The cache grows on demand: a short request does not allocate the full window, and filling it can require substantially more memory. Use `muse-inference serve --context 131072` to set a smaller limit, or set `context = 131072` in a TOML file passed with `--config`. After upgrading, run `muse-inference pull glimmer` again to refresh a previously saved selection.

DFlash runs on the GPU and stays off by default on the CPU. Use `serve --native-kv-storage fp16` for an unquantized cache. `muse-inference pull 1.0` still selects Glimmer 1.0 with a 131,072-token default.

`muse-inference serve` looks for the ROCm runtime in this order and puts the first complete match first on the worker's library path, printing `ROCm runtime: …`, unless it already leads the path (elsewhere on the path, it moves to the front):

1. AMD's ROCm runtime packages installed for the same Python (the user site included).
2. `$ROCM_PATH/lib`.
3. `/opt/rocm/lib`.

Only a runtime of the worker's ROCm release (10) that provides every library it links (`libamdhip64.so.7`, `libhipblas.so.3`, `librocblas.so.5`) is used. The release comes from the version of AMD's runtime packages, or for a system ROCm from its `include/rocm-core/rocm_version.h`, else its `.info/version`. A ROCm 6 or 7 installation, one that does not state its version, or one missing a library is ignored. `--native-device auto` (the default) uses the GPU when one is available and the CPU otherwise; `--native-device cpu` always uses the CPU.

rocBLAS reads its GPU kernels from `ROCBLAS_TENSILE_LIBPATH` when that is set, and otherwise from the device packages beside AMD's runtime packages. If the ROCm runtime cannot be loaded, or that kernel directory has no kernels for one of your GPUs, `--native-device auto` serves on the CPU and prints one line saying why, naming any package to install; `--native-device gpu` stops with that reason instead.

## Building from source

Set `MUSE_INFERENCE_NATIVE_BACKEND=rocm`, `ROCM_PATH` to ROCm 10.0 (a system installation or AMD's `rocm-sdk-devel` package), `MUSE_INFERENCE_LIBZIP_DIR` to the CMake package of a static libzip, and `MUSE_INFERENCE_LIBZIP_LICENSE` and `MUSE_INFERENCE_ZLIB_LICENSE` to their license files. If the system assembler predates AVX-VNNI, also set `MUSE_INFERENCE_HOST_COMPILER=rocm-clang`. Then follow the source install in the [README](../README.md).
