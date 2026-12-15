#!/usr/bin/env bash
# Build the +rocm10.0 wheel inside a manylinux_2_34 container on a hosted runner and record
# what it costs: /usr/bin/time -v for the whole build and every .ninja_log.
# Usage: build-rocm-wheel-hosted.sh <output dir>   (run from the repository root)
set -euo pipefail
out=${1:?usage: build-rocm-wheel-hosted.sh <output dir>}
: "${ROCM_VERSION:?}" "${ROCM_INDEX:?}"
python=/opt/python/cp311-cp311/bin/python3
mkdir -p "$out/ninja"
dnf -y -q install time zlib-devel
# The checkout belongs to the runner's user, not to the container's root.
git config --global --add safe.directory '*'
{
  echo "image: $(cat /etc/os-release | sed -n 's/^PRETTY_NAME=//p')"
  echo "cpus: $(nproc)"
  echo "memory: $(free -g | sed -n 's/^Mem: *\([0-9]*\).*/\1/p') GiB"
  echo "gpu targets: ${MUSE_INFERENCE_GPU_TARGETS:-every target in packaging/rocm.py}"
  echo "build jobs: ${CMAKE_BUILD_PARALLEL_LEVEL:-all}"
  echo "executorch: $(git -C third-party/executorch rev-parse HEAD)"
  df -h /
} > "$out/build-info.txt"

"$python" -m venv /tmp/rocm
# rocm-sdk-devel ships the toolchain as an archive: the rocm package's rocm-sdk tool expands it and
# names its root, as the release workflow does.
/tmp/rocm/bin/pip install --no-cache-dir --index-url "$ROCM_INDEX" "rocm==$ROCM_VERSION" \
  "rocm-sdk-core==$ROCM_VERSION" "rocm-sdk-libraries==$ROCM_VERSION" "rocm-sdk-devel==$ROCM_VERSION"
/tmp/rocm/bin/rocm-sdk init --quiet
ROCM_PATH=$(/tmp/rocm/bin/rocm-sdk path --root)
if [ ! -x "$ROCM_PATH/llvm/bin/clang++" ] || [ ! -f "$ROCM_PATH/include/rocm-core/rocm_version.h" ]; then
  echo "rocm-sdk path --root named $ROCM_PATH, which has no llvm/bin/clang++ or include/rocm-core/rocm_version.h" >&2
  exit 1
fi
export ROCM_PATH

.github/scripts/build-libzip.sh /tmp/libzip
sed -n '/^\/\* zlib.h/,/^\*\//p' /usr/include/zlib.h > /tmp/zlib-LICENSE.txt
test -s /tmp/zlib-LICENSE.txt
export MUSE_INFERENCE_LIBZIP_DIR=/tmp/libzip/lib64/cmake/libzip
export MUSE_INFERENCE_LIBZIP_LICENSE=/tmp/libzip/share/licenses/libzip/LICENSE
export MUSE_INFERENCE_ZLIB_LICENSE=/tmp/zlib-LICENSE.txt

"$python" -m venv /tmp/build
/tmp/build/bin/pip install --no-cache-dir build auditwheel==6.8.2 patchelf==0.19.3.0 ninja
export PATH=/tmp/build/bin:$PATH
export MUSE_INFERENCE_NATIVE_BACKEND=rocm
# The ROCm clang and its builtins build the host code, as in the measured payload builds.
export MUSE_INFERENCE_HOST_COMPILER=rocm-clang
export MUSE_INFERENCE_BUILD_CACHE=/tmp/muse-inference-build
export CMAKE_GENERATOR=Ninja
# Code generation needs only CPU PyTorch; its +cpu build sorts above PyPI's for the pinned version.
export PIP_INDEX_URL=https://download.pytorch.org/whl/cpu
export PIP_EXTRA_INDEX_URL=https://pypi.org/simple
status=0
/usr/bin/time -v -o "$out/time-v.txt" python -m build --wheel --outdir /tmp/raw-wheel || status=$?
find "$MUSE_INFERENCE_BUILD_CACHE" -name .ninja_log -print0 2>/dev/null |
  while IFS= read -r -d '' log; do
    destination="$out/ninja/${log#"$MUSE_INFERENCE_BUILD_CACHE"/}"
    mkdir -p "$(dirname "$destination")"
    cp "$log" "$destination"
  done
df -h / >> "$out/build-info.txt"
[ "$status" -eq 0 ] || exit "$status"
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL
# The ROCm runtime stays on the system; check_wheel enforces the x86-64-v2 baseline.
auditwheel repair --plat manylinux_2_34_x86_64 --only-plat --disable-isa-ext-check \
  --exclude libamdhip64.so.7 --exclude libhipblas.so.3 --exclude librocblas.so.5 \
  --wheel-dir "$out/dist" /tmp/raw-wheel/*.whl
python packaging/check_wheel.py "$out"/dist/*.whl
ls -l "$out"/dist >> "$out/build-info.txt"
