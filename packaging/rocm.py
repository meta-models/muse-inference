"""Pins and choices of the ROCm wheel, kept in one place."""

# The ROCm release the worker is built against; the wheel carries it as its local version.
ROCM_VERSION = "10.0"
LOCAL_VERSION = f"rocm{ROCM_VERSION}"
# ggml loads its backends at run time from the worker's directory: every CPU variant,
# of which the x64 baseline loads on any x86-64 CPU, and the HIP backend.
MODULE_PATTERNS = ("libggml-cpu*.so", "libggml-hip.so")
REQUIRED_MODULES = ("libggml-cpu-x64.so", "libggml-hip.so")
# Third-party code in the worker and its modules, as ExecuTorch-relative roots. The
# wheel's notices cover exactly these, plus stb and the payload's own licenses.
LICENSE_ROOTS = (
    "backends/native/third-party/llama.cpp",
    "backends/xnnpack/third-party/FXdiv",
    "backends/xnnpack/third-party/cpuinfo",
    "backends/xnnpack/third-party/pthreadpool",
    "extension/llm/tokenizers",
    "extension/llm/tokenizers/third-party/abseil-cpp",
    "extension/llm/tokenizers/third-party/json",
    "extension/llm/tokenizers/third-party/pcre2",
    "extension/llm/tokenizers/third-party/re2",
    "kernels/optimized/third-party/eigen",
    "third-party/flatbuffers",
    "third-party/gflags",
    "third-party/json",
    "third-party/pocketfft",
)
# Libraries from outside ExecuTorch's tree: libzip is linked statically and zlib is
# bundled. The payload carries their licenses in licenses/<name>/.
PAYLOAD_LICENSES = ("libzip", "zlib")
