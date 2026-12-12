#!/usr/bin/env bash
# Print the runner's AMD GPU architecture, e.g. gfx942, from KFD topology.
# MUSE_INFERENCE_ROCM_GPU, when set, must name the same architecture.
set -euo pipefail
topology=${KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology/nodes}
archs=()
for node in "$topology"/*/properties; do
  # A container refuses the nodes of GPUs not assigned to the job (EPERM): skip them.
  version=$(awk '$1 == "gfx_target_version" { print $2 }' "$node" 2>/dev/null) || continue
  [ -n "$version" ] && [ "$version" != 0 ] || continue
  # gfx_target_version 90402 is gfx942: major, then minor and stepping in hex.
  archs+=("$(printf 'gfx%d%x%x' $((version / 10000)) $((version / 100 % 100)) $((version % 100)))")
done
if [ ${#archs[@]} -eq 0 ]; then
  echo "No readable AMD GPU found in $topology" >&2
  exit 1
fi
mapfile -t found < <(printf '%s\n' "${archs[@]}" | sort -u)
if [ ${#found[@]} -gt 1 ]; then
  echo "The runner has several GPU architectures (${found[*]}); use a runner with one" >&2
  exit 1
fi
if [ -n "${MUSE_INFERENCE_ROCM_GPU:-}" ] && [ "$MUSE_INFERENCE_ROCM_GPU" != "${found[0]}" ]; then
  echo "MUSE_INFERENCE_ROCM_GPU is $MUSE_INFERENCE_ROCM_GPU, but the runner's GPU is ${found[0]}" >&2
  exit 1
fi
echo "${found[0]}"
