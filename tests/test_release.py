"""Release assembly and retry safety using independent platform wheel archives."""

import importlib.util
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("release", ROOT / "packaging/release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / "project"
    (project / ".github").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nversion = "1.2.0.dev1"\n')
    entries = {
        "darwin-arm64": {"runner": ["self-hosted", "darwin-arm64"], "workflow": "mac_wheel.yml", "wheel_tag": "py3-none-macosx_26_0_arm64", "description": "Metal", "requirements": "macOS 26.2+"},
        "linux-x86_64-cuda-13_2": {"runner": ["self-hosted", "linux-x86_64-cuda-13_2"], "workflow": "linux_wheel.yml", "wheel_tag": "py3-none-manylinux_2_28_x86_64", "description": "CUDA fixture", "requirements": "Linux fixture"},
    }
    (project / ".github/release-platforms.json").write_text(json.dumps(entries))
    monkeypatch.setattr(module, "ROOT", project)
    for key, value in {
        "GITHUB_SHA": "a" * 40, "GITHUB_REF": "refs/tags/v1.2.0.dev1",
        "GITHUB_RUN_ID": "123", "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_WORKFLOW_REF": "owner/repo/.github/workflows/wheel.yml@refs/tags/v1.2.0.dev1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }.items():
        monkeypatch.setenv(key, value)

    def git(*args):
        if "rev-parse" in args:
            return "a" * 40
        if "ls-tree" in args:
            return "160000 commit " + "b" * 40 + "\tthird-party/executorch"
        raise AssertionError(args)

    monkeypatch.setattr(module, "command", git)
    artifacts = tmp_path / "artifacts"
    for platform, entry in entries.items():
        directory = artifacts / f"muse-inference-{platform}"
        directory.mkdir(parents=True)
        filename = f"muse_inference-1.2.0.dev1-{entry['wheel_tag']}.whl"
        with zipfile.ZipFile(directory / filename, "w") as archive:
            archive.writestr("muse_inference-1.2.0.dev1.dist-info/METADATA", "Name: muse-inference\nVersion: 1.2.0.dev1\n")
            archive.writestr("muse_inference-1.2.0.dev1.dist-info/WHEEL", f"Wheel-Version: 1.0\nTag: {entry['wheel_tag']}\n")
            archive.writestr("muse_inference/_vendor/provenance.json", json.dumps({"revision": "b" * 40}))
            archive.writestr("muse_inference/_native/worker", platform)
        module.record(directory, platform)
    return module, artifacts, tmp_path / "candidate"


def test_plan_and_collect_all_platforms(release):
    module, artifacts, candidate = release
    module.plan()
    outputs = dict(line.split("=", 1) for line in Path(os.environ["GITHUB_OUTPUT"]).read_text().splitlines())
    assert set(json.loads(outputs["platforms"])) == set(module.platforms())
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    assert len(manifest["wheels"]) == 2
    for entry in manifest["wheels"]:
        original = artifacts / f"muse-inference-{entry['platform']}" / entry["filename"]
        assert original.read_bytes() == (candidate / entry["filename"]).read_bytes()
        assert f"{module.digest(original)}  {original.name}\n" in (candidate / "SHA256SUMS").read_text()


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "commit", "ref", "version", "executorch", "bytes", "filename"])
def test_collect_rejects_incomplete_or_mixed_release(release, damage):
    module, artifacts, candidate = release
    directory = artifacts / "muse-inference-darwin-arm64"
    manifest = json.loads((directory / "release.json").read_text())
    if damage == "missing":
        shutil.rmtree(directory)
    elif damage == "extra":
        (artifacts / "muse-inference-unexpected").mkdir()
    elif damage == "bytes":
        with next(directory.glob("*.whl")).open("ab") as stream:
            stream.write(b"tampered")
    else:
        if damage == "duplicate":
            manifest["wheels"] *= 2
        elif damage == "filename":
            manifest["wheels"][0]["filename"] = "../outside.whl"
        else:
            manifest[damage] = "different"
        (directory / "release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        module.collect(artifacts, candidate, False)
    assert not candidate.exists()


def test_record_checks_embedded_pin_and_tag(release):
    module, artifacts, _ = release
    directory = artifacts / "muse-inference-darwin-arm64"
    wheel = next(directory.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents["muse_inference/_vendor/provenance.json"] = json.dumps({"revision": "c" * 40})
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="clean, pinned"):
        module.record(directory, "darwin-arm64")


def test_duplicate_platform_tags_are_rejected(release):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries["linux-x86_64-cuda-13_2"]["wheel_tag"] = entries["darwin-arm64"]["wheel_tag"]
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="duplicate wheel tag"):
        module.plan()


@pytest.mark.parametrize("metadata", ["expanded", "compressed", "missing", "extra"])
def test_linux_compressed_platform_tags(release, metadata):
    from packaging.tags import parse_tag

    module, artifacts, candidate = release
    platform = "linux-x86_64-cuda-13_2"
    tag = "py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64"
    expanded = sorted(map(str, parse_tag(tag)))
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries[platform]["wheel_tag"] = tag
    path.write_text(json.dumps(entries))
    directory = artifacts / f"muse-inference-{platform}"
    old_wheel = next(directory.glob("*.whl"))
    with zipfile.ZipFile(old_wheel) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    headers = {
        "expanded": expanded,
        "compressed": [tag],
        "missing": expanded[:1],
        "extra": expanded + ["py3-none-linux_x86_64"],
    }[metadata]
    contents["muse_inference-1.2.0.dev1.dist-info/WHEEL"] = (
        "Wheel-Version: 1.0\n" + "".join(f"Tag: {value}\n" for value in headers)
    )
    old_wheel.unlink()
    with zipfile.ZipFile(directory / f"muse_inference-1.2.0.dev1-{tag}.whl", "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
    if metadata in {"missing", "extra"}:
        with pytest.raises(ValueError, match="Wheel tags differ"):
            module.record(directory, platform)
    else:
        module.record(directory, platform)
        module.collect(artifacts, candidate, False)
        assert len(module.load_bundle(candidate)["wheels"]) == 2


def test_partially_overlapping_platform_tags_are_rejected(release):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries["linux-other"] = {
        **entries["linux-x86_64-cuda-13_2"],
        "wheel_tag": "py3-none-manylinux_2_28_x86_64.manylinux_2_17_x86_64",
    }
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Overlapping"):
        module.plan()


@pytest.mark.parametrize("tag", [
    "py3-none-", "py3-none-linux_x86_64.", "py3-none-linux_x86_64..manylinux2014_x86_64",
    "py3-none-../outside", "cp313-cp313-linux_x86_64", "py3-none-linux_x86_64\n",
])
def test_invalid_wheel_tags_are_rejected(release, tag):
    module, _, _ = release
    with pytest.raises(ValueError, match="Invalid wheel tag"):
        module.wheel_tags(tag)


def test_attestation_checks_each_reusable_builder_and_commit(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    calls = []
    monkeypatch.setattr(module, "command", lambda *args: calls.append(args))
    module.attest(candidate, manifest)
    assert len(calls) == 2
    for entry, args in zip(manifest["wheels"], calls):
        workflow = module.platforms()[entry["platform"]]["workflow"]
        assert args[args.index("--signer-workflow") + 1] == f"owner/repo/.github/workflows/{workflow}"
        assert args[args.index("--signer-digest") + 1] == "a" * 40
        assert args[args.index("--source-digest") + 1] == "a" * 40
        assert args[args.index("--source-ref") + 1] == "refs/tags/v1.2.0.dev1"


def test_attestation_failure_blocks_collection(release, monkeypatch):
    module, artifacts, candidate = release
    monkeypatch.setattr(module, "attest", Mock(side_effect=RuntimeError("untrusted source")))
    with pytest.raises(RuntimeError, match="untrusted source"):
        module.collect(artifacts, candidate, True)
    assert not candidate.exists()


def test_corrupt_checksum_file_blocks_release(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    (candidate / "SHA256SUMS").write_text("stale checksum file\n")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        module.github_release(candidate)


def test_no_publication_from_branch(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    manifest = json.loads((candidate / "release.json").read_text())
    manifest["ref"] = "refs/heads/main"
    (candidate / "release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matching version tag"):
        module.github_release(candidate)


def test_release_jobs_use_stable_hardware_labels():
    import yaml

    platforms = json.loads((ROOT / ".github/release-platforms.json").read_text())
    coordinator = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    standalone = {
        job: yaml.load((ROOT / f".github/workflows/wheel-linux-{key}.yml").read_text(), Loader=yaml.BaseLoader)
        for job, key in (("linux", "cuda"), ("rocm", "rocm"))
    }
    for platform, job, key in (("darwin-arm64", "mac", "mac"),
                               ("linux-x86_64-cuda-13_2", "linux", "cuda"),
                               ("linux-x86_64-rocm-10_0", "rocm", "rocm")):
        entry = platforms[platform]
        required = ["self-hosted", platform]
        assert entry["runner"] == required
        source = f"inputs.{key}-hardware-label || vars.MUSE_INFERENCE_{key.upper()}_HARDWARE_LABEL"
        assert coordinator["jobs"][job]["with"]["hardware-label"] == "${{ " + source + " }}"
        assert coordinator["on"]["workflow_dispatch"]["inputs"][f"{key}-hardware-label"]["required"] == "false"
        workflow = yaml.load((ROOT / ".github/workflows" / entry["workflow"]).read_text(), Loader=yaml.BaseLoader)
        assert workflow["on"]["workflow_call"]["inputs"]["hardware-label"]["required"] == "false"
        selector = workflow["jobs"]["build"]["runs-on"]
        assert workflow["jobs"]["test"]["runs-on"] == selector
        default = json.dumps(required, separators=(",", ":"))
        assert f"|| '{default}'" in selector
        assert f"format('{default[:-1]},{{0}}]', toJSON(inputs.hardware-label))" in selector
        if job in standalone:
            assert standalone[job]["jobs"][job]["with"]["hardware-label"] == "${{ " + source + " }}"
        else:
            for coordinated in coordinator["jobs"].values():
                if "uses" not in coordinated:
                    route = coordinated["runs-on"]
                    assert f"|| '{default}'" in route and f"toJSON({source})" in route
                    assert route == coordinator["jobs"]["plan"]["runs-on"]


def test_persistent_runner_checkout_fetches_submodules_only_for_native_builds():
    import yaml

    for filename in ("wheel.yml", "mac_wheel.yml", "linux_wheel.yml", "rocm_wheel.yml"):
        workflow = yaml.load((ROOT / ".github/workflows" / filename).read_text(), Loader=yaml.BaseLoader)
        for name, job in workflow["jobs"].items():
            if "uses" in job:
                continue
            checkout, = (step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
            assert checkout["env"]["GIT_CONFIG_KEY_0"] == "submodule.recurse"
            assert checkout["env"]["GIT_CONFIG_VALUE_0"] == "false"
            assert checkout["env"]["GIT_CONFIG_COUNT"] == "1"
            assert (checkout.get("with", {}).get("submodules") == "true") == (name == "build")


def test_workflow_requires_all_tests_before_publish():
    import yaml

    # BaseLoader retains YAML's 'on' key instead of coercing it to boolean True.
    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert set(jobs["collect"]["needs"]) == {"plan", "mac", "linux", "rocm"}
    for platform in ("mac", "linux", "rocm"):
        assert f"needs.{platform}.result == 'success'" in jobs["collect"]["if"]
    assert set(jobs) == {"plan", "mac", "linux", "rocm", "collect", "github-release", "promote-pypi"}
    checkbox = workflow["on"]["workflow_dispatch"]["inputs"]["publish-to-pypi"]
    assert checkbox["type"] == "boolean" and checkbox["default"] == "false"
    promotion = jobs["promote-pypi"]
    assert promotion["needs"] == "plan" and promotion["environment"] == "pypi"
    assert promotion["permissions"]["id-token"] == "write" and promotion["permissions"]["contents"] == "read"
    for condition in ("github.event_name == 'workflow_dispatch'", "inputs.publish-to-pypi", "startsWith(github.ref, 'refs/tags/v')"):
        assert condition in promotion["if"]
    for job in ("mac", "linux", "rocm", "collect"):
        assert "!inputs.publish-to-pypi" in jobs[job]["if"]
    assert not any("promote_pypi.py" in str(job) for name, job in jobs.items() if name != "promote-pypi")
    publisher = jobs["github-release"]
    assert publisher["needs"] == "collect" and publisher["environment"] == "github-release"
    for condition in ("!cancelled()", "needs.collect.result == 'success'", "github.event_name == 'push'", "startsWith(github.ref, 'refs/tags/v')"):
        assert condition in publisher["if"]
    assert publisher["permissions"] == {"contents": "write", "attestations": "read"}
    inputs = [s["with"] for s in publisher["steps"] if s.get("uses", "").startswith("actions/download-artifact@")]
    assert inputs == [{"name": "release-candidate", "path": "release"}]
    assert any("python packaging/release.py github release" in s.get("run", "") for s in publisher["steps"])
    preflight = next(s for s in jobs["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    assert "required_reviewers" in preflight["run"] and "refs/tags/v" in preflight["if"]
    assert jobs["mac"]["uses"] == "./.github/workflows/mac_wheel.yml"
    assert jobs["linux"]["uses"] == "./.github/workflows/linux_wheel.yml"
    assert jobs["rocm"]["uses"] == "./.github/workflows/rocm_wheel.yml"
    for job, backend in (("mac", "metal"), ("linux", "cuda"), ("rocm", "rocm")):
        key = f"{backend}-model-path"
        assert key in workflow["on"]["workflow_dispatch"]["inputs"]
        expected_input = "${{ inputs." + key + " || vars.MUSE_INFERENCE_" + backend.upper() + "_MODEL_PATH }}"
        assert jobs[job]["with"]["model-path"] == expected_input
        reusable = yaml.load((ROOT / jobs[job]["uses"]).read_text(), Loader=yaml.BaseLoader)
        assert reusable["on"]["workflow_call"]["inputs"]["model-path"]["required"] == "true"
        build_steps = reusable["jobs"]["build"]["steps"]
        check = next(s for s in build_steps if "--check-model-only" in s.get("run", ""))
        build = next(s for s in build_steps if "python -m build --wheel" in s.get("run", ""))
        assert build_steps.index(check) < build_steps.index(build)
        assert build["run"].splitlines()[0] == "source .github/scripts/native-build-cache.sh"
        smoke = next(s for s in reusable["jobs"]["test"]["steps"] if "packaging/smoke_wheel.py" in s.get("run", ""))
        for step in (check, smoke):
            assert step["env"]["MUSE_INFERENCE_MODEL_PATH"] == "${{ inputs.model-path }}"
            assert '--model "$MUSE_INFERENCE_MODEL_PATH"' in step["run"]
    mac = yaml.load((ROOT / ".github/workflows/mac_wheel.yml").read_text(), Loader=yaml.BaseLoader)
    assert mac["jobs"]["test"]["needs"] == "build"
    assert mac["jobs"]["test"]["strategy"]["matrix"]["python"] == ["3.11", "3.13"]


@pytest.mark.parametrize(("metal", "cuda", "rocm", "allowed"), [
    ("/models/Metal copy", "/models/CUDA copy", "/models/ROCm copy", True), ("", "/models/cuda", "/rocm", False),
    ("/models/metal", "", "/rocm", False), ("relative/metal", "/cuda", "/rocm", False),
    ("/metal", "relative/cuda", "/rocm", False), ("/metal", "/cuda", "", False), ("/metal", "/cuda", "relative/rocm", False),
])
def test_release_plan_needs_every_absolute_smoke_path(metal, cuda, rocm, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "METAL_MODEL" in s.get("env", {}))
    assert "!inputs.publish-to-pypi" in step["if"]
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]],
                            env={"METAL_MODEL": metal, "CUDA_MODEL": cuda, "ROCM_MODEL": rocm}, capture_output=True)
    assert (result.returncode == 0) is allowed


@pytest.mark.parametrize(("destination", "visibility", "reviewers", "ref", "allowed"), [
    ("github-release", "private", "absent", "refs/tags/v1.2", True),
    ("github-release", "public", "false", "refs/tags/v1.2", False),
    ("github-release", "internal", "false", "refs/tags/v1.2", False),
    ("github-release", "unknown", "false", "refs/tags/v1.2", False),
    ("github-release", "public", "true", "refs/tags/v1.2", True),
    ("pypi", "private", "false", "refs/tags/v1.2", False),
    ("pypi", "private", "true", "refs/tags/v1.2", True),
    ("pypi", "private", "true", "refs/heads/main", False),
    ("github-release", "private", "true", "refs/heads/main", False),
])
def test_publication_review_policy(tmp_path, destination, visibility, reviewers, ref, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    gh = tmp_path / "gh"
    gh.write_text('''#!/bin/sh
case "$2" in
    repos/owner/repo) [ "$VISIBILITY" != unknown ] || exit 1; echo "$VISIBILITY" ;;
    repos/owner/repo/environments/*) [ "$REVIEWERS" != absent ] || exit 1; echo "$REVIEWERS" ;;
    *) exit 1 ;;
esac
''')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path), "GITHUB_REPOSITORY": "owner/repo", "GITHUB_REF": ref,
           "RELEASE_ENVIRONMENT": destination, "VISIBILITY": visibility, "REVIEWERS": reviewers}
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]], env=env, capture_output=True)
    assert (result.returncode == 0) is allowed


@pytest.mark.parametrize(("api_result", "api_exit", "allowed"), [
    ("true", 0, True), ("false", 0, False), ("", 1, False), ("true", 1, False),
])
def test_tag_preflight_requires_configured_reviewers(tmp_path, api_result, api_exit, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\nprintf "%s\\n" "{api_result}"\nexit {api_exit}\n')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path), "GITHUB_REPOSITORY": "owner/repo",
           "GITHUB_REF": "refs/tags/v1.2.0.dev1", "RELEASE_ENVIRONMENT": "github-release"}
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]], env=env, capture_output=True)
    assert (result.returncode == 0) is allowed


def test_published_github_release_is_never_overwritten(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    monkeypatch.setattr(module, "attest", lambda *args: None)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(
        [], 0, json.dumps({"isDraft": False, "assets": [{"name": w["filename"]} for w in manifest["wheels"]] + [{"name": "SHA256SUMS"}]}), "",
    ))
    original = module.command
    calls = []

    def command(*args):
        if args[0] == "git":
            return original(*args)
        calls.append(args)
        assert args[:3] == ("gh", "release", "download")
        destination = Path(args[-1])
        for path in [*candidate.glob("*.whl"), candidate / "SHA256SUMS"]:
            shutil.copy2(path, destination / path.name)
        return ""

    monkeypatch.setattr(module, "command", command)
    module.github_release(candidate)
    assert len(calls) == 1


@pytest.mark.parametrize("existing_draft", [False, True])
@pytest.mark.parametrize("damage", [None, "missing", "bytes", "checksums"])
def test_verify_draft_assets_before_publication(release, monkeypatch, existing_draft, damage):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    wheel = manifest["wheels"][0]["filename"]
    monkeypatch.setattr(module, "attest", lambda *args: None)
    existing = subprocess.CompletedProcess([], 0, '{"isDraft": true, "assets": []}', "")
    absent = subprocess.CompletedProcess([], 1, "", "release not found")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: existing if existing_draft else absent)
    original = module.command
    calls = []

    def command(*args):
        if args[0] == "git":
            return original(*args)
        calls.append(args)
        if "--notes-file" in args:
            notes = Path(args[args.index("--notes-file") + 1]).read_text()
            assert "darwin-arm64" in notes and "linux-x86_64-cuda-13_2" in notes
            assert "pip install ./muse_inference-*.whl" in notes and "pypi" not in notes.lower()
        if args[:3] == ("gh", "release", "download"):
            dest = Path(args[-1])
            for path in [*candidate.glob("*.whl"), candidate / "SHA256SUMS"]:
                shutil.copy2(path, dest / path.name)
            if damage == "missing":
                (dest / wheel).unlink()
            elif damage in ("bytes", "checksums"):
                (dest / (wheel if damage == "bytes" else "SHA256SUMS")).write_bytes(b"bad")
        return ""

    monkeypatch.setattr(module, "command", command)
    if damage:
        with pytest.raises(ValueError, match="asset.*differs"):
            module.github_release(candidate)
    else:
        module.github_release(candidate)
    actions = [args for args in calls if args[:2] == ("gh", "release")]
    expected = ([] if existing_draft else ["create"]) + ["upload", "download"] + ([] if damage else ["edit"])
    assert [args[2] for args in actions] == expected
    if not existing_draft:
        assert "--draft" in actions[0] and "--prerelease" in actions[0]
    upload = next(args for args in actions if args[2] == "upload")
    assert sum("prebuilt wheel" in arg for arg in upload) == 2
    assert str(candidate / "SHA256SUMS") in upload
    if not damage:
        assert "--draft=false" in actions[-1]


ROCM = "linux-x86_64-rocm-10_0"


def add_github_only_row(module, artifacts, *, name_version=None, metadata_version=None):
    """A GitHub-only ROCm row that shares the CUDA row's wheel tag under a local version."""
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries[ROCM] = {
        **entries["linux-x86_64-cuda-13_2"], "runner": ["self-hosted", ROCM], "workflow": "rocm_wheel.yml",
        "description": "ROCm fixture", "local_version": "rocm10.0",
    }
    path.write_text(json.dumps(entries))
    tag, version = entries[ROCM]["wheel_tag"], "1.2.0.dev1+rocm10.0"
    directory = artifacts / f"muse-inference-{ROCM}"
    directory.mkdir()
    with zipfile.ZipFile(directory / f"muse_inference-{name_version or version}-{tag}.whl", "w") as archive:
        archive.writestr(f"muse_inference-{version}.dist-info/METADATA",
                         f"Name: muse-inference\nVersion: {metadata_version or version}\n")
        archive.writestr(f"muse_inference-{version}.dist-info/WHEEL", f"Wheel-Version: 1.0\nTag: {tag}\n")
        archive.writestr("muse_inference/_vendor/provenance.json", json.dumps({"revision": "b" * 40}))
        archive.writestr("muse_inference/_native/worker", ROCM)
    return directory


def test_github_only_row_shares_a_pypi_tag_under_its_local_version(release):
    module, artifacts, candidate = release
    module.record(add_github_only_row(module, artifacts), ROCM)
    module.collect(artifacts, candidate, False)
    names = {w["filename"] for w in module.load_bundle(candidate)["wheels"]}
    assert "muse_inference-1.2.0.dev1+rocm10.0-py3-none-manylinux_2_28_x86_64.whl" in names
    assert len(names) == 3
    assert set(module.pypi_platforms()) == {"darwin-arm64", "linux-x86_64-cuda-13_2"}


@pytest.mark.parametrize(("name_version", "metadata_version", "error"), [
    ("1.2.0.dev1", None, r"Expected muse_inference-1\.2\.0\.dev1\+rocm10\.0-"),
    ("1.2.0.dev1+rocm6.4", None, r"Expected muse_inference-1\.2\.0\.dev1\+rocm10\.0-"),
    (None, "1.2.0.dev1", "Package metadata differs"),
])
def test_github_only_wheel_carries_its_local_version(release, name_version, metadata_version, error):
    module, artifacts, _ = release
    directory = add_github_only_row(module, artifacts, name_version=name_version, metadata_version=metadata_version)
    with pytest.raises(ValueError, match=error):
        module.record(directory, ROCM)


@pytest.mark.parametrize("local", ["ROCm10.0", "rocm 10.0", "+rocm10.0", "rocm10.", "", 10])
def test_invalid_local_versions_are_rejected(release, local):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries[ROCM] = {**entries["linux-x86_64-cuda-13_2"], "local_version": local}
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Invalid local version"):
        module.plan()


def test_rows_sharing_a_local_version_must_not_overlap(release):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    for name in (ROCM, f"{ROCM}-copy"):
        entries[name] = {**entries["linux-x86_64-cuda-13_2"], "local_version": "rocm10.0"}
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Overlapping"):
        module.plan()


@pytest.mark.parametrize("tag", ["py3-none-macosx_26_0_arm64", "py3-none-manylinux_2_34_x86_64.macosx_26_0_arm64"])
def test_only_linux_rows_may_set_a_local_version(release, tag):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries[ROCM] = {**entries["linux-x86_64-cuda-13_2"], "wheel_tag": tag, "local_version": "rocm10.0"}
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Only Linux rows may set a local version"):
        module.plan()


@pytest.mark.parametrize("github_only", [True, False])
def test_release_notes_tell_local_version_users_to_upgrade_from_github(release, github_only):
    module, artifacts, candidate = release
    if github_only:
        module.record(add_github_only_row(module, artifacts), ROCM)
    module.collect(artifacts, candidate, False)
    note = module.github_only_note(module.load_bundle(candidate)["wheels"])
    assert ("`pip install -U muse-inference` replaces them with the next PyPI release" in note) is github_only


def test_rocm_release_row_is_github_only_and_built_from_source():
    import yaml

    entry = json.loads((ROOT / ".github/release-platforms.json").read_text())["linux-x86_64-rocm-10_0"]
    assert entry["local_version"] == "rocm10.0" and entry["wheel_tag"] == "py3-none-manylinux_2_34_x86_64"
    workflow = yaml.load((ROOT / ".github/workflows/rocm_wheel.yml").read_text(), Loader=yaml.BaseLoader)
    steps = workflow["jobs"]["build"]["steps"]
    build = next(s for s in steps if "python -m build --wheel" in s.get("run", ""))
    assert build["env"]["MUSE_INFERENCE_NATIVE_BACKEND"] == "rocm"
    for library in ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"):
        assert f"--exclude {library}" in build["run"]
    assert "python packaging/check_wheel.py dist/*.whl" in build["run"]
    toolchain = next(s for s in steps if "rocm-sdk-devel" in s.get("run", ""))
    tests = workflow["jobs"]["test"]["steps"]
    runtime = next(s for s in tests if "rocm-sdk-device-" in s.get("run", ""))
    for step in (toolchain, runtime):
        # AMD's index alone, never added beside PyPI.
        assert '--index-url "$ROCM_INDEX"' in step["run"] and "extra-index" not in step["run"]
    # The device package follows the runner's detected GPU; an override must agree with it.
    assert "arch=$(.github/scripts/rocm-gpu-arch.sh)" in runtime["run"] and '"rocm-sdk-device-$arch==' in runtime["run"]
    assert runtime["env"]["MUSE_INFERENCE_ROCM_GPU"] == "${{ inputs.gpu }}"
    assert workflow["on"]["workflow_call"]["inputs"]["gpu"]["default"] == ""
    for name in ("rocm_wheel.yml", "wheel.yml", "wheel-linux-rocm.yml"):
        assert "|| 'gfx" not in (ROOT / ".github/workflows" / name).read_text()  # no silent default
    names = [s.get("name", "") for s in tests]
    preflight = names.index("Check rocBLAS has kernels for the runner's GPU")
    assert "missing_rocm_kernels()" in tests[preflight]["run"]
    assert names.index("Install wheel and test dependencies") < preflight < names.index("Run full test suite")
    assert workflow["env"]["ROCM_INDEX"] == "https://stable.repo.amd.com/rocm/whl-next/"
    libzip = (ROOT / ".github/scripts/build-libzip.sh").read_text()
    assert "sha256sum -c" in libzip and "BUILD_SHARED_LIBS=OFF" in libzip



@pytest.mark.parametrize(("versions", "override", "result"), [
    ([90402], "", "gfx942"),
    ([90402, 90402], "gfx942", "gfx942"),
    ([90010], "", "gfx90a"),
    ([110000], "", "gfx1100"),
    ([90402], "gfx950", "MUSE_INFERENCE_ROCM_GPU is gfx950, but the runner's GPU is gfx942"),
    ([90402, 90500], "", "several GPU architectures (gfx942 gfx950)"),
    ([], "", "No readable AMD GPU found"),
    ([90402, 90500], "unreadable", "gfx942"),
    ([90402], "all unreadable", "No readable AMD GPU found"),
])
def test_rocm_runner_architecture_is_detected(tmp_path, versions, override, result):
    if "unreadable" in override and os.geteuid() == 0:
        pytest.skip("root reads files with mode 000")
    for index, version in enumerate([0, *versions]):
        (tmp_path / str(index)).mkdir()
        (tmp_path / str(index) / "properties").write_text(f"cpu_cores_count 4\ngfx_target_version {version}\n")
    # In a container, the nodes of GPUs not assigned to the job refuse reads (EPERM).
    if override == "unreadable":
        (tmp_path / "2" / "properties").chmod(0)
    if override == "all unreadable":
        for node in tmp_path.glob("*/properties"):
            node.chmod(0)
    if "unreadable" in override:
        override = ""
    env = {**os.environ, "KFD_TOPOLOGY": str(tmp_path), "MUSE_INFERENCE_ROCM_GPU": override}
    proc = subprocess.run([str(ROOT / ".github/scripts/rocm-gpu-arch.sh")], env=env, capture_output=True, text=True)
    if result.startswith("gfx"):
        assert (proc.returncode, proc.stdout.strip()) == (0, result)
    else:
        assert proc.returncode == 1 and result in proc.stderr
