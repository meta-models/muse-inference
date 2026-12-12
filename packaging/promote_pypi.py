"""Promote a published GitHub Release to PyPI without rebuilding its wheels."""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import release

INDEX_ATTEMPTS = 12


def github_wheels(directory: Path, context: dict, repo: str) -> dict:
    """Download and authenticate the entire release before contacting PyPI."""
    tag = context["ref"].removeprefix("refs/tags/")
    platforms = release.platforms()
    names = {
        platform: f"muse_inference-{release.wheel_version(context['version'], info)}-{info['wheel_tag']}.whl"
        for platform, info in platforms.items()
    }
    expected = sorted([*names.values(), "SHA256SUMS"])
    info = json.loads(release.command(
        "gh", "release", "view", tag, "--repo", repo, "--json", "tagName,isDraft,assets",
    ))
    if info["tagName"] != tag or info["isDraft"] is not False:
        raise ValueError(f"Expected a published GitHub Release for {tag}")
    if sorted(asset["name"] for asset in info["assets"]) != expected:
        raise ValueError("Unexpected or missing GitHub Release assets")
    release.command("gh", "release", "download", tag, "--repo", repo, "--dir", str(directory))
    if sorted(p.name for p in directory.iterdir()) != expected:
        raise ValueError("Downloaded GitHub Release asset set differs from expected")
    wheels = [release.inspect_wheel(directory / name, p, context) for p, name in names.items()]
    if (directory / "SHA256SUMS").read_bytes() != release.checksums(wheels).encode():
        raise ValueError("GitHub Release SHA256SUMS differs from the downloaded wheels")
    release.attest(directory, {**context, "wheels": wheels})
    # The whole release is verified above; GitHub-only wheels stay on the GitHub Release.
    pypi = release.pypi_platforms()
    return {w["filename"]: w for w in wheels if w["platform"] in pypi}


def require_not_yanked(metadata: dict, label: str) -> None:
    if metadata.get("yanked") is True:
        raise ValueError(f"PyPI {label} is yanked: {metadata.get('yanked_reason') or 'no reason provided'}")
    if metadata.get("yanked") is not False:
        raise ValueError(f"PyPI {label} has no valid yanked status")


def published_files(version: str, wheels: dict) -> dict:
    """Reject anything unexpected or conflicting, even if other files are still missing."""
    url = f"https://pypi.org/pypi/muse-inference/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            listing = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise
    require_not_yanked(listing["info"], f"release {version}")
    published = {}
    for entry in listing["urls"]:
        name = entry["filename"]
        if name not in wheels or name in published:
            raise ValueError(f"Unexpected or duplicate PyPI file: {name}")
        require_not_yanked(entry, name)
        if entry["digests"]["sha256"] != wheels[name]["sha256"] or entry["size"] != wheels[name]["size"]:
            raise ValueError(f"PyPI already has different bytes for {name}; use a new version")
        published[name] = entry
    return published


def verify_tagged_attestation(wheel: Path, workflow_ref: str) -> None:
    release.command(
        sys.executable, "-m", "pypi_attestations", "verify", "attestation",
        "--identity", f"https://github.com/{workflow_ref}", str(wheel),
    )


def verify_pypi_provenance(wheel: Path, version: str, repo: str, workflow_ref: str) -> None:
    # Verify one PyPI Integrity API response against both policies. `verify pypi` checks
    # the repository and Trusted Publisher; it does not pin the workflow or tag.
    url = f"https://pypi.org/integrity/muse-inference/{version}/{wheel.name}/provenance"
    provenance_file = wheel.parent / "provenance.json"
    with urllib.request.urlopen(url, timeout=30) as response:
        provenance_file.write_bytes(response.read())
    release.command(
        sys.executable, "-m", "pypi_attestations", "verify", "pypi",
        "--repository", f"https://github.com/{repo}", "--provenance-file", str(provenance_file), str(wheel),
    )
    # Only a PyPI Publish predicate counts, not a valid build attestation for the same bytes.
    # The CLI above verified these signed statements; verify their signer against our tag too.
    found = False
    for bundle in json.loads(provenance_file.read_bytes())["attestation_bundles"]:
        for attestation in bundle["attestations"]:
            statement = json.loads(base64.b64decode(attestation["envelope"]["statement"], validate=True))
            if statement["predicateType"] != "https://docs.pypi.org/attestations/publish/v1":
                continue
            Path(f"{wheel}.publish.attestation").write_text(json.dumps(attestation))
            verify_tagged_attestation(wheel, workflow_ref)
            found = True
    if not found:
        raise ValueError(f"No PyPI publish attestation for {wheel.name}")


def verify_pypi_file(entry: dict, remote: dict, version: str, repo: str, workflow_ref: str) -> None:
    url = urlsplit(remote["url"])
    if (url.scheme, url.netloc) != ("https", "files.pythonhosted.org"):
        raise ValueError(f"Unexpected PyPI file URL for {entry['filename']}")
    # Keep public readbacks separate from the GitHub bytes we might upload.
    with tempfile.TemporaryDirectory() as temporary:
        wheel = Path(temporary) / entry["filename"]
        with urllib.request.urlopen(remote["url"], timeout=60) as response, wheel.open("wb") as output:
            shutil.copyfileobj(response, output)
        if wheel.stat().st_size != entry["size"] or release.digest(wheel) != entry["sha256"]:
            raise ValueError(f"Downloaded PyPI wheel differs from the GitHub Release: {wheel.name}")
        verify_pypi_provenance(wheel, version, repo, workflow_ref)


def publish(wheel: Path, workflow_ref: str) -> None:
    release.command(sys.executable, "-m", "pypi_attestations", "sign", str(wheel))
    verify_tagged_attestation(wheel, workflow_ref)
    release.command(
        "uv", "publish", "--trusted-publishing", "always", "--publish-url", "https://upload.pypi.org/legacy/",
        str(wheel), f"{wheel}.publish.attestation",
    )


def main() -> None:
    if os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or os.environ.get("PUBLISH_TO_PYPI") != "true":
        raise ValueError("PyPI promotion requires workflow_dispatch with PUBLISH_TO_PYPI=true")
    context = release.context()
    release.require_tag(context)
    repo = os.environ.get("GITHUB_REPOSITORY")
    workflow_ref = os.environ.get("GITHUB_WORKFLOW_REF")
    if not repo or workflow_ref != f"{repo}/.github/workflows/wheel.yml@{context['ref']}":
        raise ValueError("PyPI promotion requires the tagged wheel workflow in this repository")

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        wheels = github_wheels(directory, context, repo)
        version = context["version"]
        existing = published_files(version, wheels)
        # Complete the read-only preflight before even signing the first missing wheel.
        for name, remote in existing.items():
            verify_pypi_file(wheels[name], remote, version, repo, workflow_ref)
        if existing.keys() == wheels.keys():
            print(f"PyPI {version} already contains every PyPI wheel of the verified GitHub Release")
            return
        for name in wheels:
            if name not in existing:
                publish(directory / name, workflow_ref)

        # PyPI may not list a newly uploaded wheel immediately. Never retry a write here.
        for attempt in range(INDEX_ATTEMPTS):
            public = published_files(version, wheels)
            if public.keys() == wheels.keys():
                for name, remote in public.items():
                    verify_pypi_file(wheels[name], remote, version, repo, workflow_ref)
                print(f"Verified all {len(wheels)} PyPI wheels of the GitHub Release on PyPI {version}")
                return
            if attempt + 1 < INDEX_ATTEMPTS:
                time.sleep(10)
        raise ValueError("The GitHub Release's PyPI wheels did not all appear on PyPI")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
