import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/rocm-hosted-build.yml"
BUILD = ROOT / ".github/scripts/build-rocm-wheel-hosted.sh"
FETCH = ROOT / ".github/scripts/fetch-executorch-fork.sh"


def load(path):
    # BaseLoader retains YAML's 'on' key instead of coercing it to boolean True.
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_hosted_build_runs_only_when_dispatched_and_never_on_a_self_hosted_runner():
    workflow = load(WORKFLOW)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["runner"]["default"] == "ubuntu-latest" and inputs["runner"]["type"] == "choice"
    (job,) = workflow["jobs"].values()
    assert job["runs-on"] == "${{ inputs.runner }}" and "self-hosted" not in WORKFLOW.read_text()
    assert "permissions" not in job and "secrets.GITHUB_TOKEN" not in WORKFLOW.read_text()
    # Even so, the first step refuses any runner that is not GitHub-hosted.
    guard = job["steps"][0]
    assert guard["name"] == "Require a GitHub-hosted runner"
    assert guard["env"]["RUNNER_KIND"] == "${{ runner.environment }}"
    for kind, code in (("github-hosted", 0), ("self-hosted", 1), ("", 1)):
        result = subprocess.run(["bash", "-c", guard["run"]], env={**os.environ, "RUNNER_KIND": kind}, capture_output=True)
        assert result.returncode == code, kind


def test_the_fork_deploy_key_is_an_environment_secret_limited_to_the_default_branch():
    (job,) = load(WORKFLOW)["jobs"].values()
    assert job["environment"] == "rocm-hosted-build"
    releasing = (ROOT / ".github/RELEASING.md").read_text()
    section = releasing[releasing.index("## Hosted ROCm build"):releasing.index("## Linux CUDA")]
    for words in ("`rocm-hosted-build` environment", "`main` only", "environment secret `EXECUTORCH_FORK_DEPLOY_KEY`"):
        assert words in section


def test_hosted_build_defaults_to_the_pull_request_targets():
    rocm = {}
    exec((ROOT / "packaging/rocm.py").read_text(), rocm)
    inputs = load(WORKFLOW)["on"]["workflow_dispatch"]["inputs"]
    targets = inputs["gpu-targets"]["default"].split(";")
    assert targets == ["gfx942", "gfx950"] and set(targets) <= set(rocm["GPU_TARGETS"].split(";"))
    assert inputs["build-jobs"]["default"] == "2"
    (job,) = load(WORKFLOW)["jobs"].values()
    build = next(s for s in job["steps"] if "docker run" in s.get("run", ""))
    assert build["env"]["MUSE_INFERENCE_GPU_TARGETS"] == "${{ inputs.gpu-targets }}"
    assert build["env"]["CMAKE_BUILD_PARALLEL_LEVEL"] == "${{ inputs.build-jobs }}"
    for name in ("MUSE_INFERENCE_GPU_TARGETS", "CMAKE_BUILD_PARALLEL_LEVEL", "ROCM_INDEX", "ROCM_VERSION"):
        assert f"-e {name}" in build["run"]


def test_hosted_build_uses_the_manylinux_image_its_wheel_is_repaired_to():
    workflow = load(WORKFLOW)
    assert workflow["env"]["MANYLINUX_IMAGE"] == "quay.io/pypa/manylinux_2_34_x86_64"
    script = BUILD.read_text()
    assert "--plat manylinux_2_34_x86_64" in script
    assert "python packaging/check_wheel.py" in script
    release = load(ROOT / ".github/workflows/rocm_wheel.yml")
    assert workflow["env"]["ROCM_INDEX"] == release["env"]["ROCM_INDEX"]
    assert workflow["env"]["ROCM_VERSION"] == release["env"]["ROCM_VERSION"]
    # The same system libraries stay out of the wheel as in the release build.
    release_build = next(s for s in release["jobs"]["build"]["steps"] if "auditwheel repair" in s.get("run", ""))
    assert re.findall(r"--exclude (\S+)", script) == re.findall(r"--exclude (\S+)", release_build["run"])


def test_hosted_build_installs_amd_packages_from_amds_index_alone():
    script = BUILD.read_text()
    amd = next(line for line in script.splitlines() if "--index-url" in line)
    assert '--index-url "$ROCM_INDEX"' in amd and "extra-index" not in amd
    assert "rocm-sdk-devel" in script.split(amd, 1)[1].splitlines()[1]  # the continued install line
    # CPU PyTorch for code generation; the PyTorch index is unset before the wheel is repaired.
    assert script.index("PIP_INDEX_URL=https://download.pytorch.org/whl/cpu") < script.index("python -m build")
    assert script.index("unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL") < script.index("auditwheel repair")


def test_hosted_build_records_time_and_ninja_logs_even_when_the_build_fails():
    script = BUILD.read_text()
    assert '/usr/bin/time -v -o "$out/time-v.txt" python -m build' in script
    assert "export CMAKE_GENERATOR=Ninja" in script and " ninja" in script
    timed = script.index("/usr/bin/time -v")
    assert timed < script.index("-name .ninja_log") < script.index('[ "$status" -eq 0 ] || exit "$status"')
    (job,) = load(WORKFLOW)["jobs"].values()
    uploads = [s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
    measurements = next(u for u in uploads if u["with"]["name"] == "rocm-hosted-build-measurements")
    assert measurements["if"] == "always()"
    for path in ("out/time-v.txt", "out/ninja/", "out/build-info.txt"):
        assert path in measurements["with"]["path"]
    wheel = next(u for u in uploads if "dist/*.whl" in u["with"]["path"])
    assert wheel["with"]["if-no-files-found"] == "error"


def test_hosted_build_actions_are_pinned_to_commits():
    (job,) = load(WORKFLOW)["jobs"].values()
    actions = [s["uses"] for s in job["steps"] if "uses" in s]
    assert actions and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", action) for action in actions)
    checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["submodules"] == "false" and checkout["with"]["persist-credentials"] == "false"
    assert checkout["env"]["GIT_CONFIG_KEY_0"] == "submodule.recurse" and checkout["env"]["GIT_CONFIG_VALUE_0"] == "false"


def test_hosted_scripts_are_executable():
    for script in (BUILD, FETCH):
        assert os.access(script, os.X_OK), script
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_fork_fetch_needs_the_deploy_key(tmp_path):
    env = {key: value for key, value in os.environ.items() if key != "EXECUTORCH_FORK_DEPLOY_KEY"}
    result = subprocess.run(["bash", str(FETCH)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Set the EXECUTORCH_FORK_DEPLOY_KEY secret" in result.stderr


def test_fork_fetch_signs_in_as_git_against_githubs_host_key():
    script = FETCH.read_text()
    assert 'git config submodule.third-party/executorch.url "git@github.com:${url#*@github.com:}"' in script
    assert "StrictHostKeyChecking=yes" in script and "IdentitiesOnly=yes" in script
    assert "github.com ssh-ed25519 " in script
    assert "submodule update --init --depth 1 third-party/executorch" in script
    (job,) = load(WORKFLOW)["jobs"].values()
    fetch = next(s for s in job["steps"] if s.get("run", "") == ".github/scripts/fetch-executorch-fork.sh")
    assert fetch["env"]["EXECUTORCH_FORK_DEPLOY_KEY"] == "${{ secrets.EXECUTORCH_FORK_DEPLOY_KEY }}"


def test_the_runner_input_offers_only_github_hosted_labels():
    runner = load(WORKFLOW)["on"]["workflow_dispatch"]["inputs"]["runner"]
    # A choice, not free text, so a dispatch cannot route the deploy key to a persistent machine.
    assert runner["type"] == "choice" and runner["default"] in runner["options"]
    assert runner["options"] and all(re.fullmatch(r"ubuntu-(latest|\d{2}\.\d{2})", label) for label in runner["options"])


@pytest.mark.parametrize(("missing", "code"), [(None, 0), ("llvm/bin/clang++", 1), ("include/rocm-core/rocm_version.h", 1)])
def test_the_hosted_toolchain_root_comes_from_rocm_sdk(tmp_path, missing, code):
    script = BUILD.read_text()
    block = script[script.index('"$python" -m venv /tmp/rocm'):script.index("export ROCM_PATH")]
    venv, root, log = tmp_path / "rocm", tmp_path / "root", tmp_path / "calls"
    (venv / "bin").mkdir(parents=True)
    tools = {"pip": f'echo "pip $*" >> {log}',
             "rocm-sdk": f'echo "rocm-sdk $*" >> {log}; [ "$1" != path ] || echo {root}'}
    for name, body in tools.items():
        (venv / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (venv / "bin" / name).chmod(0o755)
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    for relative in ("llvm/bin/clang++", "include/rocm-core/rocm_version.h"):
        if relative != missing:
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text("")
            (root / relative).chmod(0o755)
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + block.replace("/tmp/rocm", str(venv)) + 'echo "$ROCM_PATH"\n'],
                            env={**os.environ, "python": str(python), "ROCM_INDEX": "https://amd.invalid/", "ROCM_VERSION": "10.0.0"},
                            capture_output=True, text=True)
    assert result.returncode == code, result.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == ("pip install --no-cache-dir --index-url https://amd.invalid/ rocm==10.0.0 rocm-sdk-core==10.0.0 "
                        "rocm-sdk-libraries==10.0.0 rocm-sdk-devel==10.0.0")
    assert calls[1:] == ["rocm-sdk init --quiet", "rocm-sdk path --root"]
    assert (result.stdout.strip() == str(root)) if code == 0 else ("has no llvm/bin/clang++" in result.stderr)
