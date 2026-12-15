# Releasing muse-inference

One release version and Git tag cover every supported platform. Each platform
builds and tests on its own machine. The coordinator collects the verified wheels
and publishes them together on GitHub Releases.

## Adding a model release

Stage a canonical model’s `serving` profile in `models.yaml` as soon as its tokenizer is packaged. Use `backends: {}` until real exports exist: the profile is not a downloadable checkpoint. The `glimmer_1_5` profile and `"1.5"` alias are staged this way. Never point an existing family alias at an empty profile.

A platform can have one backend group per engine: a `.pte` group and a native
group whose variants are `.ptn` exports. A group's engine comes from its
variants' declared files, so a `.ptn` group must list `files`, and a group that
mixes `.pte` and `.ptn` is refused. `pull` takes the first default, in catalog
order, that the installed worker can serve: the ROCm wheel runs only the native
engine, the CUDA and Mac wheels only `.pte`. A variant the installation cannot
serve is refused before anything downloads. A variant may list `sha256` digests
for its files: `pull` checks them against the Hub's record before downloading
and against the downloaded bytes after.

A native variant can also carry a vision package: `vision` names its `.ptn` and
`vision_manifest` its pair manifest. Both are listed in `files`, they go
together, and `pull` downloads them with the model. Add them to a released
model only once the ExecuTorch revision the wheels pin serves native vision:
until then `serve` refuses images with `.ptn` models, and the CI image smoke
covers only the CUDA `.pte` export.

When Glimmer 1.5 is ready, fill in its Metal and CUDA `backends` with tested default variants, immutable Hub revisions, and complete export file lists. Then change `glimmer: glimmer_1_0` to `glimmer: glimmer_1_5` and ship the updated catalog in a new wheel. Keep `"1.0": glimmer_1_0` and its exports. `pull glimmer` saves the selected `.pte` and `serving.tokenizer` together; bare `serve` uses that saved pair offline. Updating the wheel alone does not change a user's existing selection.

The canonical name is the default OpenAI model ID. Glimmer 1.0 sets `serving.model_id` for existing API clients. A release profile supplies the worker, tokenizer, tool parser and agent reasoning levels. A variant inherits the profile and can override individual fields, including its API ID. An empty `reasoning_efforts` list disables reasoning controls in agent launches.

The shipped adapter in `python/src/muse_inference/glimmer.py` uses the pinned Glimmer worker, chat protocol and export layout. A new checkpoint can reuse that adapter when compatible. A different model family needs its serving implementation packaged and exercised with an installed wheel before it is added to the catalog. Give a changed tokenizer its own directory so a pinned model keeps its original assets. For a new serving profile, test the OpenAI-compatible endpoint through to the prompt handed to the worker; a direct `AutoTokenizer` render alone does not test the server adapter. The bundled `glimmer_1_0` uses the pinned compatibility renderer. Other tokenizer directories use their own HF template.

## Workflow ownership

| File | Responsibility |
| --- | --- |
| [workflows/wheel.yml](workflows/wheel.yml) | Coordinate platform tests, collect verified artifacts, and publish the verified GitHub draft after any configured review. |
| [workflows/mac_wheel.yml](workflows/mac_wheel.yml) | Build the Mac wheel, check installation on Python 3.11/3.13, run the full suite and a live Metal smoke test. |
| [workflows/linux_wheel.yml](workflows/linux_wheel.yml) | Build and audit CUDA 13.2 wheels and run installation, full-suite and live GPU tests. |
| [workflows/wheel-linux-cuda.yml](workflows/wheel-linux-cuda.yml) | Validate Linux independently on a runner with a local CUDA export. |
| [workflows/rocm_wheel.yml](workflows/rocm_wheel.yml) | Build the ROCm 10.0 wheel from source and run installation, full-suite and live GPU tests. |
| [workflows/wheel-linux-rocm.yml](workflows/wheel-linux-rocm.yml) | Validate the ROCm wheel independently on a runner with a local `.ptn`. |
| [release-platforms.json](release-platforms.json) | Required platforms, runner labels, wheel tags, build workflow identities, and download-table descriptions. |
| [../packaging/release.py](../packaging/release.py) | Artifact metadata, complete-set validation, provenance checks, upload retries and release notes. |

Linux CUDA requirements, validation, checkpoint reproduction and the offline
builder are in **Linux CUDA** below. All three of `darwin-arm64`,
`linux-x86_64-cuda-13_2` and `linux-x86_64-rocm-10_0` are required. There is no
automatic fallback to a partial platform set.

Platform workflows are reusable `workflow_call` workflows, called from the
same commit as the coordinator. They do not publish independently.

The coordinator currently runs on the Mac, including collection/publication.
Those operations need Python, `gh`, and network access, but no GPU or native
toolchain. We do not depend on GitHub-hosted machines. Keep the Mac runner
online until publication finishes.

## Artifact contract

Each build uploads an Actions artifact named `muse-inference-<platform>` containing:

- Exactly one standard Python `.whl` file.
- `release.json`: package version, source commit/ref, ExecuTorch gitlink, platform,
  wheel filename, size and SHA-256. Generate it with `packaging/release.py record`.
- `SHA256SUMS` for that wheel.

The Mac wheel tag is `py3-none-macosx_26_0_arm64`; the native worker and Metal
library target macOS 26.2, which the CLI checks before serving. Python 3.11+ is
required. ExecuTorch remains pinned by its exact gitlink, not a moving branch.
The coordinated Linux release uses `py3-none-manylinux_2_34_x86_64`. The separate offline builder targets manylinux 2.28. The release manifest records the exact tag expected for each platform.

A platform row may set `local_version`, for example `rocm10.0`. Its wheel is
versioned `<version>+<local_version>` and may share a wheel tag with a PyPI row.
It ships on the GitHub Release with the other wheels and is never promoted to
PyPI, which refuses local versions. Only Linux rows may set one. Like every
row, it is required for collection and promotion, so its build gates the
release. A Linux wheel with ROCm provenance (`backend: rocm`, `rocm_version`,
`gpu_targets`) must carry the local version `rocm<rocm_version>`; its ROCm
runtime libraries stay unbundled. Its users install and upgrade from the
GitHub Release: PEP 440 orders `0.2.0+rocm10.0` above `0.2.0` but below
`0.2.1`, so `pip install -U muse-inference` would replace it with the next
PyPI wheel. The release notes say so whenever such a wheel is attached.
A local version must be canonical (no leading zeros in a numeric segment), since
installers treat `rocm10.00` and `rocm10.0` as the same version. A row may set
`quickstart`, a list of commands that the release notes show for that platform
beside the shared `pull` and `serve` quickstart.

Build workflows attest their wheels, including on non-publishing manual runs.
Verification checks the platform's reusable workflow identity, workflow commit,
source commit/ref, version, embedded ExecuTorch revision, wheel tag and checksum.
A Linux artifact never needs to execute on the Mac for collection to succeed.

After **all platform tests pass**, collection rejects missing/extra platforms
and mixed or altered artifacts. It creates one `release-candidate` Actions
artifact with every wheel, a combined manifest and `SHA256SUMS`. The publishing
job consumes only that candidate; it never rebuilds a wheel.

## Runner setup

Run every self-hosted runner as a dedicated build identity, never as a person:
jobs execute unsandboxed with the runner account's filesystem permissions, its
home directory, Git configuration and credentials, and anyone who can push a
workflow to this repository can run code there. The runner account must have no
access to a person's home directory or credentials. Temporary workspaces are not
a sandbox.

All machines need Python 3.11+, Git and an authenticated [GitHub CLI](https://cli.github.com/).
Registration requires repository administration access. The native build jobs must also be able to fetch the private fork; this repository's `GITHUB_TOKEN` is not a cross-repo credential. To verify the configured org SSH remote, use `git ls-remote --symref org-26752604@github.com:fairinternal/executorch_guac.git HEAD` as the runner account. Meta-managed laptops use SKS; devservers use SAge. For a dedicated unattended service identity, provision an approved GitHub App with read access rather than a PAT. Builds sync the submodule URL and fetch the committed gitlink, not the tip returned by the diagnostic.

The Mac additionally
needs macOS 26.2+, Xcode/Metal and a macOS 26.2+ SDK. The Linux runner needs the CUDA 13.2 toolkit, a compatible driver and GPU, and an x86-64-v3 CPU for Glimmer checkpoints. The wheel ABI and validation hardware are in **Linux CUDA** below.

```sh
gh auth login
gh auth refresh --hostname github.com --scopes workflow
gh auth setup-git
```

Register **persistent, repository-scoped** self-hosted runners once. In
**Settings → Actions → Runners**, add the platform label to each runner and keep
GitHub's default `self-hosted` label. Hardware labels are optional and separate:

| Runner | Required custom label | Example optional hardware label |
| --- | --- | --- |
| Apple silicon / Metal | `darwin-arm64` | `M2` |
| Linux / CUDA 13.2 | `linux-x86_64-cuda-13_2` | `A100` |
| Linux / ROCm 10.0 | `linux-x86_64-rocm-10_0` | `MI300X` |

By default the workflows match any runner with the required platform label.
To narrow a manual run, pass any of `-f mac-hardware-label=M2`,
`-f cuda-hardware-label=A100` and `-f rocm-hardware-label=MI300X`. For a default
filter, including on tag pushes, set `MUSE_INFERENCE_MAC_HARDWARE_LABEL`,
`MUSE_INFERENCE_CUDA_HARDWARE_LABEL` or `MUSE_INFERENCE_ROCM_HARDWARE_LABEL` in
repository Actions variables. A dispatch input overrides the corresponding
variable; leave them unset for no hardware filter. Use one additional label per
platform, not a comma-separated list. For example, an M5 labeled `darwin-arm64` is
eligible when no Mac hardware filter is configured.

For a new runner, use the matching archive and setup instructions from GitHub,
verify its checksum, and pass `--labels darwin-arm64`, `--labels linux-x86_64-cuda-13_2`
or `--labels linux-x86_64-rocm-10_0` to `./config.sh` (optionally `darwin-arm64,M2`,
`linux-x86_64-cuda-13_2,A100` or `linux-x86_64-rocm-10_0,MI300X`). For an existing runner, edit its labels in Settings; do not
register a duplicate. Keep `./run.sh` or the runner service online across
runs. No dispatch, retry, tag, or promotion needs a new runner label.

Configure the **listener's environment** before starting it: on the M2 set
`DEVELOPER_DIR` to the full Xcode installation with Metal. On the A100 set
`CUDA_HOME`/`PATH` for CUDA 13.2, `MUSE_INFERENCE_CXX_RUNTIME_DIR` if the
system C++ runtime is too old, and `TMPDIR` on an executable volume with space
for a clean build. Each release workflow sets `MUSE_INFERENCE_BUILD_CACHE` to
a fresh private directory under `TMPDIR` (or `RUNNER_TEMP` when unset) and
remove it when the build step exits, including on failure. Existing local
build caches and model weights are not used as cleanup targets. If the runner
is forcibly killed or loses power, an orphaned `muse-inference-build.*`
directory can remain; remove it only after confirming no build owns it.
On the ROCm runner, the build installs ROCm 10.0's toolchain from AMD's package
index (`rocm-sdk init` expands it; `rocm-sdk path --root` names its root) and
builds a static libzip, so it needs outbound access to AMD's index and
libzip.org, plus a C/C++ toolchain, CMake and zlib headers. If the system
assembler predates AVX-VNNI (binutils older than 2.36), set the repository
variable `MUSE_INFERENCE_HOST_COMPILER` to `rocm-clang`. It is repository-wide:
every ROCm runner then builds the wheel's host code with ROCm's clang, the same
compiler for every release wheel. Unset, the build uses the system compiler.
Without `MUSE_INFERENCE_ROCM_MODEL_PATH`, the ROCm smoke pulls the catalog's
default `.ptn` (each file's SHA-256 checked) into a Hub cache that persists on
the runner, `MUSE_INFERENCE_ROCM_HF_HOME` or else the runner's tool cache, so it
downloads again only when the catalog's pin changes. Set
`MUSE_INFERENCE_ROCM_MODEL_PATH` to smoke-test a local `.ptn` instead. When that
model needs them, set
`MUSE_INFERENCE_ROCM_TOKENIZER` to its bundled tokenizer profile (e.g.
`tokenizers/glimmer_1_5`) and `MUSE_INFERENCE_ROCM_SMOKE_BUDGET_SCALE` to a
positive integer that multiplies the smoke's per-turn token budgets (e.g. `4`
for a model that reasons longer). `MUSE_INFERENCE_ROCM_SECOND_MODEL_PATH`, when
set, names a second `.ptn` that the test job also smoke-tests, with
`MUSE_INFERENCE_ROCM_SECOND_TOKENIZER` and
`MUSE_INFERENCE_ROCM_SECOND_SMOKE_BUDGET_SCALE` when that model needs them,
else the default tokenizer and budgets. The ROCm test reports are kept 7 days. The test job reads
the runner's GPU architecture from KFD topology, installs its AMD device package
(the GPU kernels of rocBLAS and hipBLASLt) and checks that rocBLAS has kernels
for it before testing;
a runner must have one GPU architecture. `MUSE_INFERENCE_ROCM_GPU` is optional
and, when set, must match it. The ROCm wheel is required for every release,
like the others.
Keep any required outbound proxy, with both `no_proxy` and `NO_PROXY`
including `localhost,127.0.0.1,::1`. Labels route jobs; they do not install or
validate the hardware or toolchain.

The generic installed-wheel smoke on Mac and CUDA requires an explicitly
configured runner-local model; it never pulls a default. On ROCm it pulls the
catalog's default `.ptn` unless a local model is configured. Supply an absolute
model path or an export directory containing exactly one model: a `.pte` on Mac
and CUDA, a `.ptn` on ROCm. A CUDA export also requires a matching
`aoti_cuda_blob.ptd` beside that PTE. The ROCm smoke serves on the GPU and fails
when the HIP backend does not load. Keep
snapshot filenames intact rather than passing a resolved Hub blob path.
Use an export compatible with the backend's local-model serving defaults.

## Hosted ROCm build

`rocm-hosted-build.yml` builds the `+rocm10.0` wheel on a GitHub-hosted runner, inside
the `manylinux_2_34` image, and uploads `/usr/bin/time -v` for the build, every
`.ninja_log` and a short build summary, then the wheel itself. It runs only when
dispatched; it is not part of a release and gates nothing. It installs ROCm from
AMD's index and its build tools from PyPI, and its first step fails unless the
runner is GitHub-hosted.

It reads one secret from the `rocm-hosted-build` environment, which an admin
creates once (Settings, Environments, New environment):
- name: `rocm-hosted-build`;
- deployment branches: selected branches, `main` only, so a run dispatched from
  any other branch cannot read the secret;
- environment secret `EXECUTORCH_FORK_DEPLOY_KEY`: the private half of a
  read-only deploy key on the ExecuTorch fork, since this repository's
  `GITHUB_TOKEN` cannot read the fork. Do not add it as a repository secret.

```sh
gh workflow run rocm-hosted-build.yml
gh workflow run rocm-hosted-build.yml -f gpu-targets=gfx942
```

The first builds gfx942 and gfx950 with 2 compile jobs on `ubuntu-latest`; the
second builds gfx942 alone. The runner input is a choice of GitHub-hosted
labels, so the deploy key cannot reach a self-hosted machine; a larger runner
joins the choice in the workflow once the organization creates one.

## Linux CUDA

### Platform and checkpoints

The wheel requires Python 3.11+, glibc 2.34+, an x86-64-v2 CPU for its native
payload, and an NVIDIA driver supporting CUDA 13.2. The wheel tag encodes only
the glibc ABI; the CPU and GPU requirements are separate. Glimmer 1.0's
AOTInductor checkpoints require an x86-64-v3 CPU. The validated hardware is an
80 GB A100 (sm80). Ada, RTX 5090 and other architectures are not validated:
claim support only after a prefill and live-generation test on that
architecture.

Auditwheel repairs the raw wheel to `manylinux_2_34_x86_64` and verifies the
glibc ABI. Its ISA check is disabled because it assumes x86-64-v1;
`packaging/check_wheel.py` enforces the x86-64-v2 maximum instead. The checker
also inspects ELF dependencies, loader diagnostics including unresolved symbol
versions, bundled-library placement, and runtime search paths.

The wheel bundles the GNU C++ runtime. Installing and serving need no PyTorch,
compiler, or CUDA toolkit, only the NVIDIA driver. Source builds use PyTorch
2.15.0 with CUDA 13.2 for code generation and native headers.

`glimmer_1_0` has five CUDA variants in `models.yaml`. The recommended 17G
image-and-text DFlash2 export uses a 131,056-token context. The four earlier
text-only exports cover 17G and Dynamic with DFlash2 or solo decoding. Those
four were validated on A100 with static widths 1, 2, 4, 8, 16, 32 and 64,
dynamic widths 65 and 512, and eight concurrent short requests. Their export
commands and validation details are recorded with the
[text-only checkpoints](https://huggingface.co/SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE/tree/59b51f6dac8f13920ef8fef494210dc1da2339bc).
The catalog records the image checkpoint's separate revision.

### Validation

Both Python 3.11 and 3.13 verify binary-only installation and run the full
suite. Python 3.13 also runs two live tests with the installed wheel:

- `packaging/smoke_wheel.py` serves the runner's configured export at a
  4,096-token context and covers tools, streaming, session isolation, cache
  reuse, and disconnect recovery.
- `packaging/smoke_image_wheel.py --cuda-default` pulls `glimmer_1_0`, serves
  it with catalog defaults, verifies the worker arguments, and generates
  answers for two distinct images.

Known gap: no CI job sends a full-length request. The smoke test caps context
at 4,096 tokens, and the image test uses the catalog context with short
prompts. Verify a near-128K request manually on the A100 before claiming
full-length coverage.

### Reproducing the 17G text-solo export

The published checkpoints were exported with ExecuTorch `e735e903`. The
commands below run the same 17G text-solo recipe with the package's current
ExecuTorch pin. The script defaults (`--forward-sizes 1,4`, `--max-kv-seqs 16`)
match CI's smaller configuration, so the overrides are required. This recipe
covers the text-solo variant only; record the image variant's recipe with its
checkpoint before regenerating it.

Check that `"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" --version` reports
CUDA 13.2 before starting. The exporter reads the compiler version after
writing the PTE and PTD. If that lookup fails, the directory can contain
binaries without `provenance.json`. Correct `CUDA_HOME` and retry with a fresh
`--output-dir`. The exporter refuses to overwrite existing artifacts.

```sh
hf download meta-models/Muse-Glimmer-30B-GGUF \
  Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --revision b44f1072cf75e918a1b82a3a17b45c4389b076e7 --local-dir models
ET_CUDA_TARGET_SMEM_BYTES=101376 ATEN_CPU_CAPABILITY=avx2 TORCHINDUCTOR_CPP_MARCH=x86-64-v3 \
  python packaging/export_cuda.py --checkpoint models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --forward-sizes 1,2,4,8,16,32,64 --max-kv-seqs 24
```

The exporter verifies the source checksum and writes the PTE, its companion
PTD, and `provenance.json`. For the cell-layout export with 131072 shared KV
cells, four live sessions, eight cached prefixes, and four capture slots leave
8191 tokens per slot after reserving one padding cell.

### Offline manylinux builder

Run `python packaging/build_manylinux.py --prepare-only` on a connected Linux
x86-64 host. It downloads the CPython 3.11 build wheels, initializes the pinned
ExecuTorch CUDA submodules, and packages their sources with the STB image and
resize headers and license from ExecuTorch's CMake pin. To supply a trusted
local copy of STB, set `MUSE_INFERENCE_STB_INCLUDE_DIR` during preparation.
Preparation records the muse-inference source fingerprint and archive checksum.
Repeat preparation after switching commits or editing the package sources.

This standalone builder targets manylinux 2.28. Coordinated GitHub releases use
the manylinux 2.34 wheel from `linux_wheel.yml`.

With the manylinux image preloaded and CUDA 13.2 installed, run
`python packaging/build_manylinux.py`. The container builds from the prepared
archive with networking disabled. Use the same `--wheelhouse` path for both
commands if you override the default.

### Changing the CUDA baseline

- pip tags encode OS, architecture and Python, not CUDA versions. Keep one
  CUDA baseline per Linux architecture; two baselines must not produce the
  same wheel filename or compatibility tag.
- Renaming a wheel does not establish manylinux compatibility. Audit the ABI
  and CPU baseline before recording or attesting.
- Update the `release-platforms.json` entry (identifier, runner labels,
  `wheel_tag`, requirements) and the coordinator's Linux condition together.
- Claim a new baseline or GPU architecture only after real-hardware
  validation: clean build, binary-only installation, the full suite on Python
  3.11/3.13, and live smoke tests on the target GPU and driver.
- Keep the ExecuTorch pin coordinated across platforms. The model recipe lives
  in the pinned submodule.

## Run without publishing

Push a review branch containing these workflows, then:

```sh
gh workflow run wheel.yml --ref YOUR_BRANCH \
  -f metal-model-path=/absolute/path/on/mac/metal-export \
  -f cuda-model-path=/absolute/path/on/linux/cuda-export \
  -f rocm-model-path=/absolute/path/on/rocm/model.ptn
gh run list --workflow wheel.yml --branch YOUR_BRANCH
python packaging/release_runner.py RUN_ID
```

This runs enabled platform builds, full tests, live smoke tests, attestations,
and collection. A branch run cannot publish. The three persistent runners pick
up their jobs automatically; `release_runner.py RUN_ID` only watches the run.

Validate Linux independently with a local export on the runner host:

```sh
gh workflow run wheel-linux-cuda.yml --ref YOUR_BRANCH -f model-path=/absolute/path/to/cuda-export
gh run list --workflow wheel-linux-cuda.yml --branch YOUR_BRANCH
python packaging/release_runner.py RUN_ID
```

On the ROCm runner, run `wheel-linux-rocm.yml` the same way with
`-f model-path=/absolute/path/to/model.ptn`, or without it to smoke-test the
catalog's default `.ptn`.

For a tagged release, configure the repository Actions variables
`MUSE_INFERENCE_METAL_MODEL_PATH` (path on the Mac) and
`MUSE_INFERENCE_CUDA_MODEL_PATH` (path on the CUDA runner).
`MUSE_INFERENCE_ROCM_MODEL_PATH` (a `.ptn` on the ROCm runner) is optional:
without it, the ROCm smoke tests the catalog's default `.ptn`. A branch
rehearsal can supply any path via its dispatch input instead. Each path must be
absolute; the runner checks a local export before compiling.
PyPI-only promotion does not build or smoke-test, so it needs none of the paths.
The separate CUDA image regression still tests the catalog's `pull` and `serve`
semantics; it never supplies a missing path for the generic wheel smoke.

The Linux workflow builds and attests the wheel, tests installation on Python
3.11 and 3.13, and runs the live smoke and image tests on Python 3.13. It
uploads the `muse-inference-linux-x86_64-cuda-13_2` Actions artifact. Wheel
ABI, checker coverage, and live-test details are in **Linux CUDA** above.
Shared releases record manifests and checksums through the coordinator's
artifact contract.

## Publish

A version tag publishes only to GitHub Releases. While the repository is
private, no deployment reviewer is required. Existing protection rules on the
`github-release` environment are still honored. For a non-private repository,
configure at least one **required reviewer** on `github-release` before tagging.
PyPI promotion is a separate, optional manual action and always requires a
reviewer on the `pypi` environment, even for a private repository.

Point the checkout's `origin` at that repository. Start with all source and
workflow changes committed on `main`. Set the same unused version in
`pyproject.toml` and `python/src/muse_inference/__init__.py`. Only a pushed
`v<version>` tag matching the package version can publish:

```sh
release_version=$(python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
git tag -a "v${release_version}" -m "muse-inference ${release_version}"
git push --atomic origin main "v${release_version}"
gh run list --workflow wheel.yml --branch "v${release_version}"
python packaging/release_runner.py RUN_ID
```

Keep all three runners online. Jobs can begin as machines become available, but
publication waits for all three platforms to pass. A missing runner leaves its job
queued rather than silently dropping a platform.

After collection and any configured environment review, the publishing job stages
the three verified wheels and the combined `SHA256SUMS` on a draft release, then
downloads all four assets from the draft and compares their SHA-256 hashes
with the candidate. Only when all four match does it publish the release,
with a download table in the release notes. `.devN` releases are marked as
prereleases.

You can watch from any authenticated checkout with `gh run watch RUN_ID --exit-status`
(or the `release_runner.py` wrapper). Stopping the watcher does not cancel the
run or remove any runner. To cancel intentionally, use `gh run cancel RUN_ID`.

## Optional: publish those same wheels to PyPI

Skip this step for a GitHub-only release. A Git tag push has no PyPI opt-in.
After the GitHub Release exists, a maintainer can open **Actions → Build and
release wheels → Run workflow**, select that **tag** (not `main`), and check
**Promote an existing GitHub Release to PyPI**. From the CLI:

```sh
gh workflow run wheel.yml --ref "v${release_version}" -f publish-to-pypi=true
gh run list --workflow wheel.yml --branch "v${release_version}" --event workflow_dispatch
python packaging/release_runner.py PROMOTION_RUN_ID  # Mac coordinator only
```

Before the first opt-in, configure a separate `pypi` GitHub environment with a
required reviewer. Configure a PyPI Trusted Publisher (pending publisher for a
new project) for project `muse-inference`, owner `meta-models`, repository
`muse-inference`, workflow `wheel.yml`, environment `pypi`. These are **not**
prerequisites for a GitHub-only release. Use a tag that contains this workflow.

Approve the `pypi` deployment for the promotion run. It verifies the published
GitHub wheels, checksums and GitHub build attestations against the tag, then
publishes those bytes without rebuilding or starting a CUDA runner. On retry,
existing files must be unyanked and match both the GitHub wheel bytes and the
signing identity of this exact tagged `wheel.yml` workflow. A yanked file or
provenance mismatch stops the retry before any missing wheel is uploaded.
The same checks apply to the public files read back after upload. A failed
promotion does not change the GitHub Release.

## Failure and retry

```sh
gh run view RUN_ID --log-failed
gh run rerun RUN_ID --failed
python packaging/release_runner.py RUN_ID
```

Retries reuse successful jobs and artifacts on the same persistent runners;
do not mix artifacts from different runs or commits.
Reports remain in `test-results-<platform>-<python>` Actions artifacts. The live
smoke covers tools (including reversed parallel results), parallel child sessions,
prefix reuse, streaming/disconnect recovery and multi-turn isolation.

If draft verification fails, the release stays unpublished. If the release was
already published, a retry downloads the three wheels and `SHA256SUMS` and compares
their bytes against the candidate without rewriting the release. A mismatch
fails the retry; use a new version rather than replacing published assets or
moving a published tag.
