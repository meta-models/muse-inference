# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

You need macOS on Apple silicon, or Linux with an NVIDIA GPU or an AMD GPU supported by ROCm 10.0. Python 3.11+.

## Quickstart

<details>
<summary>Create a Python environment (Conda or uv)</summary>

With Conda:

```sh
conda create -yn muse-inference python=3.12
conda activate muse-inference
```

Or [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
```

</details>

> **Temporary until release:** Update these wheel installation instructions before publishing the first release.

Download **one wheel** from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) into an empty folder. Choose `macosx_26_0_arm64` for Apple silicon on macOS 26.2+, or `manylinux_2_34_x86_64` without `+rocm` for x86-64 Linux with glibc 2.34+ and an NVIDIA driver supporting CUDA 13.2. For an AMD GPU, follow [AMD GPUs (ROCm)](#amd-gpus-rocm) first. From that folder, run:

```sh
python -m pip install ./muse_inference-*.whl
muse-inference pull glimmer
muse-inference serve
```

This opens a server at `http://127.0.0.1:8000`. Press **Ctrl+C** to stop it.

### AMD GPUs (ROCm)

The ROCm build is published on [GitHub Releases](https://github.com/meta-models/muse-inference/releases) only, as the `+rocm10.0` wheel (`muse_inference-<version>+rocm10.0-py3-none-manylinux_2_34_x86_64.whl`). It needs x86-64 Linux with glibc 2.34+, the AMD GPU driver, and the ROCm 10.0 runtime. It has been run on the AMD Instinct MI300X (gfx942); it also carries untested GPU code for gfx908, gfx90a, gfx950, gfx1010–gfx1012, gfx1030–gfx1036, gfx1100–gfx1103, gfx1150–gfx1152, gfx1200 and gfx1201.

Install the ROCm 10.0 runtime into the same Python environment, from AMD's package index only (these packages have no other dependencies). The device package, `rocm-sdk-device-<arch>`, carries the rocBLAS and hipBLASLt GPU kernels for one GPU architecture (about 1.6 GB for gfx942), so install the one for your GPU. For an MI300X or MI325X that is gfx942:

```sh
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  rocm-sdk-core==10.0.0 rocm-sdk-libraries==10.0.0 rocm-sdk-device-gfx942==10.0.0
```

For an MI350X or MI355X, use `rocm-sdk-device-gfx950==10.0.0` instead; for a Radeon RX 7900 XTX, `rocm-sdk-device-gfx1100==10.0.0`. To find your GPU's architecture, run the following and install a device package for each architecture it prints:

```sh
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do awk '$1 == "gfx_target_version" && $2 { printf "gfx%d%x%x\n", int($2 / 10000), int($2 / 100) % 100, $2 % 100 }' "$f" 2>/dev/null; done | sort -u
```

Or use a system-wide ROCm 10.0 installation instead. Then install the `+rocm10.0` wheel with the commands above; that step uses PyPI as usual. Upgrade the same way, from GitHub Releases: `pip install -U muse-inference` would replace the ROCm build with the next PyPI wheel.

`muse-inference serve` looks for the ROCm runtime in this order and puts the first match on the worker's library path, printing `ROCm runtime: …`, unless it is already there:

1. AMD's ROCm runtime packages in the same Python environment.
2. `$ROCM_PATH/lib`.
3. `/opt/rocm/lib`.

Only a runtime that provides `libamdhip64.so.7`, such as ROCm 10.0, is used; a ROCm 6 installation is ignored. `--native-device auto` (the default) uses the GPU when one is available and the CPU otherwise; `--native-device cpu` always uses the CPU.

If the ROCm runtime cannot be loaded, or AMD's runtime packages lack the device package for one of your GPUs, `--native-device auto` serves on the CPU and prints one line saying why, naming any package to install; `--native-device gpu` stops with that reason instead.

> **Temporary — remove before the Glimmer 1.5 release:** The example below is for testing local release candidates.

For a local release-candidate `.pte`, you can choose the tokenizer folder directly:

```sh
muse-inference serve --model /path/to/rc.pte --tokenizer tokenizers/glimmer_1_5
```

Use an absolute folder path for a tokenizer outside the package. Relative tokenizer paths refer to bundled resources. The server renders with that folder’s chat template; the bundled `glimmer_1_0` keeps its original serving template for compatibility. With the 1.5 template, `reasoning_effort` accepts `low`, `medium`, `high`, and `xhigh` (default).

<details>
<summary>Install from source</summary>

Linux builds require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime. For a ROCm build instead, set `MUSE_INFERENCE_NATIVE_BACKEND=rocm`, `ROCM_PATH` to ROCm 10.0 (a system installation or AMD's `rocm-sdk-devel` package), `MUSE_INFERENCE_LIBZIP_DIR` to the CMake package of a static libzip, and `MUSE_INFERENCE_LIBZIP_LICENSE` and `MUSE_INFERENCE_ZLIB_LICENSE` to their license files. If the system assembler predates AVX-VNNI, also set `MUSE_INFERENCE_HOST_COMPILER=rocm-clang`.
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

From the repository root, install the package and build the native worker. Source builds need Git read access to the pinned private `fairinternal/executorch_guac` submodule via the organization’s SSH remote. If you already initialized the old submodule, first save any local ExecuTorch edits, then run `git submodule sync -- third-party/executorch` and `git submodule update --init -- third-party/executorch`. Installing a prebuilt wheel does not require access to the fork.

```sh
pip install -e .
```

</details>

## Use it

Pick one:

**1. Coding agent**

Install [Pi](https://github.com/earendil-works/pi),
[Oh My Pi](https://omp.sh), [Hermes Agent](https://hermes-agent.nousresearch.com/),
or [OpenCode](https://opencode.ai), then launch from your project directory:

```sh
muse-inference serve pi
```

Replace `pi` with `omp`, `hermes`, or `opencode` as needed.
Quitting the agent stops the server.

**2. Chat in your browser**

Install [Open WebUI](https://openwebui.com/) with [uv](https://docs.astral.sh/uv/getting-started/installation/), then launch it:

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-inference serve --launch open-webui
```

Opens `http://127.0.0.1:8080`. Chats stay on your machine.

<img src="img/open-webui-demo.png" alt="Chatting with Muse Glimmer in Open WebUI" width="600">

**3. Python**

```python
from muse_inference import Client

g = Client()
print(g.generate("Name a coffee shop on the moon."))
```

Chat with history:

```python
messages = [{"role": "user", "content": "Give that shop a tagline."}]
print(g.chat(messages)["choices"][0]["message"]["content"])
```

With an image:

```python
print(g.generate("What's in this photo?", image="photo.jpg"))
```

**4. HTTP API**

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-30B",
    "messages": [{"role": "user", "content": "Say hello."}]
  }'
```

## Help

```sh
muse-inference pull --help
muse-inference serve --help
```

[default_config.toml](default_config.toml) documents the configuration settings.
