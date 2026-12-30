# Glimmer 1.5 on Apple M5 Max

This opt-in source experiment targets single-session Metal INT4 generation. The patches apply to the ExecuTorch and MLX revisions pinned by Muse. Ordinary builds, model files and serving defaults are unchanged.

## What changes

With 15 DFlash2 proposals, the target verifies one anchor and 15 proposed tokens together. [The ExecuTorch patch](verify16.patch) uses Metal tensor operations for the five matching 16-row projections. It preserves the exported split boundaries, accumulation order and activation scales. It also submits part of the target graph early so GPU work can overlap CPU encoding.

Two optimizations build on this verification path.

- The draft model needs only 16 candidates from each row of 202,048 logits. The selector progressively reduces 128 entries to 16 while preserving tie order. It checks the sort and slice wiring, rejects recycled logits slots and falls back when another operation needs the full partition.
- The target quantizer writes INT8 codes once in the order the adjacent projection reads them. A second reader or a rejected projection gets the original row-major view on demand. The five projection kernels can skip their repeated rearrangement of those codes.

These paths require Apple arm64, custom Metal kernels, an M5 Max GPU with NAX support, an explicit opt-in and a matching graph. The separate [MLX patch](share-source.patch) shares cached shader source across queued primitives. It was present in every measured configuration and remains active regardless of the kernel flags.

## Results

The [per-request data](packed.csv) comes from a 40-core M5 Max with 64 GiB unified memory on battery, using the full 52-layer Glimmer 1.5 Metal INT4 text export, one 65,536-token session, Q4 KV storage and no prefix reuse. The model snapshot was `e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9`. A test build rotated the three variants within one raw JSONL worker. Each variant ran five prompts for 96 greedy tokens each, one warmup pass and three timed passes. Pass zero is excluded from the rates.

| Configuration | Decode tok/s | Including prefill and JSONL | Median sampled decode peak MiB |
|---|---:|---:|---:|
| 16-row verification baseline | 75.33 | 63.66 | 1652.67 |
| Add draft shortlist | 78.81 | 65.76 | 1568.00 |
| Add target activation packing | **80.51** | **66.92** | **1567.44** |

The baseline already includes the experimental verification kernels and shared shader source. The two incremental changes improved aggregate decode by 6.87% and throughput including prefill by 5.11%. Rates divide total generated tokens by summed time. Fourteen of 15 timed pairs improved. All 20 prompt/pass groups including warmup produced identical token IDs across variants.

The last column is the median of per-request peaks sampled at 10 ms intervals after the reported prefill duration. Typical decode footprint stayed near 1534 MiB. The shared allocator limits conclusions about lifetime peak memory. In separate launches with one prefix snapshot, lifetime peaks with packing disabled and enabled were 2779 and 2781 MiB.

Seven native tests passed on the M5 Max, including tied logits, recycled slots and forced restoration at widths 4096, 6656 and 19968. A release worker matched 25 reference requests at seven or 15 proposals, including fixed-seed sampling, short outputs and a prefix edit. Another 22 matched with packing disabled. The backend and tests passed syntax checks with custom kernels disabled. Linux and other Macs still need native testing.

## Reproduce

Use a disposable checkout with the [macOS prerequisites](../../README.md#install-from-source), an active virtual environment and a local Glimmer 1.5 Metal INT4 text export. Run from the repository root. The first editable install initializes the selected submodules. The second builds the patched worker.

```sh
git submodule update --init -- third-party/executorch
uv pip install -e .
git -C third-party/executorch apply "$PWD/experiments/m5-max/verify16.patch"
git -C third-party/executorch/backends/mlx/third-party/mlx apply "$PWD/experiments/m5-max/share-source.patch"
uv pip install -e .
native=$(python -c 'from muse_inference.resources import native_dir; print(native_dir())')
worker="$native/muse_glimmer_batching_worker"
```

Start fresh workers to compare the same three configurations. The single-process test switches used for the table are excluded from the patches. Reverse the order on a second run to check for drift. The benchmark uses the locally cached model by default and accepts `--model /path/to/model.pte`.

```sh
compare_metal_kernel_settings() {
  ET_MLX_MUSE_GLIMMER_VERIFY16_NAX=1 \
  ET_MLX_MUSE_GLIMMER_DRAFT_SHORTLIST="$1" \
  ET_MLX_MUSE_GLIMMER_PACK_ACTIVATIONS="$2" \
  python scripts/benchmark_metal.py --worker "$worker" --single-q4 \
    --draft 15 --tokens 96 --repeats 3
}
compare_metal_kernel_settings 0 0
compare_metal_kernel_settings 1 0
compare_metal_kernel_settings 1 1
```

For a separate memory check with one prefix snapshot, run `ET_MLX_MUSE_GLIMMER_VERIFY16_NAX=1 python scripts/profile_metal_memory.py --worker "$worker" --draft 15`. Both optimizations follow the verification opt-in unless overridden. Omit all three flags to disable the custom Glimmer paths.

The measurements used a local incremental build with the matching MLX revision's prebuilt Metal library and runtime shader compilation. A compiler cache permission error required disabling disk caching during the tests. The source build above uses the standard Xcode Metal toolchain.
