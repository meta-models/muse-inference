"""Exercise promotion against in-memory GitHub and PyPI, never real publishers."""

import base64
import hashlib
import io
import json
import socket
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

VERSION = "1.2.0.dev1"
TAG = f"v{VERSION}"
REF = f"refs/tags/{TAG}"
REPO = "owner/repo"
WORKFLOW = f"{REPO}/.github/workflows/wheel.yml@{REF}"
COMMIT, PIN = "a" * 40, "b" * 40
INDEX = f"https://pypi.org/pypi/muse-inference/{VERSION}/json"
TAGS = {"mac": "py3-none-macosx_26_0_arm64", "linux": "py3-none-manylinux_2_34_x86_64"}
NAMES = {p: f"muse_inference-{VERSION}-{tag}.whl" for p, tag in TAGS.items()}
LOCALS = {}  # Platforms published on GitHub only, by their local version label.
PUBLISH = "https://docs.pypi.org/attestations/publish/v1"


def hosted_provenance(identity=WORKFLOW, predicate_type=PUBLISH):
    statement = json.dumps({"predicateType": predicate_type}).encode()
    attestation = {"envelope": {"statement": base64.b64encode(statement).decode()}, "mock_signer": identity}
    return {"version": 1, "attestation_bundles": [{"publisher": {"kind": "GitHub", "repository": REPO},
                                                  "attestations": [attestation]}]}


def wheel_bytes(platform, *, version=None, pin=PIN):
    version = version or (f"{VERSION}+{LOCALS[platform]}" if platform in LOCALS else VERSION)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        prefix = f"muse_inference-{VERSION}.dist-info/"
        archive.writestr(prefix + "METADATA", f"Name: muse-inference\nVersion: {version}\n")
        archive.writestr(prefix + "WHEEL", f"Tag: {TAGS[platform]}\n")
        archive.writestr("muse_inference/_vendor/provenance.json", json.dumps({"revision": pin}))
    return data.getvalue()


class Registries:
    """Only the release reads, verification commands and explicit PyPI upload are accepted."""

    def __init__(self):
        self.assets = {name: wheel_bytes(p) for p, name in NAMES.items()}
        self.assets["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(self.assets[NAMES[p]]).hexdigest()}  {NAMES[p]}\n" for p in sorted(TAGS)
        ).encode()
        self.view = {"tagName": TAG, "isDraft": False, "assets": [{"name": n} for n in self.assets]}
        self.pypi = {}  # Uploaded bytes, separate from the source assets.
        self.listings = []  # Optional index responses, in order, before the actual listing.
        self.served_bytes = {}  # Simulate CDN corruption independent of the index hash.
        self.provenance = {name: hosted_provenance() for name in NAMES.values()}
        self.events = []
        self.fail_on = None

    def record(self, *event):
        self.events.append(event)
        if self.fail_on == event:
            raise subprocess.CalledProcessError(1, event)

    def command(self, *args):
        if args[0] == "git" and args[3:] == ("rev-parse", "HEAD"):
            return COMMIT
        if args[0] == "git" and args[3:] == ("ls-tree", "HEAD", "third-party/executorch"):
            return f"160000 commit {PIN}\tthird-party/executorch"
        if args == ("gh", "release", "view", TAG, "--repo", REPO, "--json", "tagName,isDraft,assets"):
            self.record("view")
            return json.dumps(self.view)
        if args[:-1] == ("gh", "release", "download", TAG, "--repo", REPO, "--dir"):
            self.record("download")
            destination = Path(args[-1])
            assert not list(destination.iterdir())
            for name, data in self.assets.items():
                (destination / name).write_bytes(data)
        elif args[:3] == ("gh", "attestation", "verify"):
            name = Path(args[3]).name
            platform = next(p for p in TAGS if NAMES[p] == name)
            assert args[4:] == (
                "--repo", REPO, "--signer-workflow", f"{REPO}/.github/workflows/{platform}.yml",
                "--signer-digest", COMMIT, "--source-digest", COMMIT, "--source-ref", REF,
            )
            self.record("builder", name)
        elif args[:3] == (sys.executable, "-m", "pypi_attestations"):
            wheel = Path(args[-1])
            if args[3:-1] == ("sign",):
                self.record("sign", wheel.name)
                Path(f"{wheel}.publish.attestation").write_text("mock signature")
            elif args[3:-1] == ("verify", "attestation", "--identity", f"https://github.com/{WORKFLOW}"):
                sidecar = Path(f"{wheel}.publish.attestation").read_text()
                if sidecar == "mock signature":
                    self.record("signature", wheel.name)
                else:
                    self.record("public signer", wheel.name)
                    if json.loads(sidecar)["mock_signer"] != WORKFLOW:
                        raise subprocess.CalledProcessError(1, args)
            else:
                assert args[3:-2] == ("verify", "pypi", "--repository", f"https://github.com/{REPO}",
                                      "--provenance-file")
                assert json.loads(Path(args[-2]).read_bytes()) == self.provenance[wheel.name]
                assert wheel.read_bytes() == self.pypi[wheel.name]
                self.record("provenance", wheel.name)
        elif args[:2] == ("uv", "publish"):
            assert args[2:-2] == ("--trusted-publishing", "always", "--publish-url", "https://upload.pypi.org/legacy/")
            wheel = Path(args[-2])
            assert args[-1] == f"{wheel}.publish.attestation" and Path(args[-1]).is_file()
            assert wheel.name not in self.pypi and wheel.read_bytes() == self.assets[wheel.name]
            self.record("upload", wheel.name)
            self.pypi[wheel.name] = wheel.read_bytes()
        else:
            pytest.fail(f"Unexpected external command: {args}")
        return ""

    def entry(self, name):
        data = self.pypi[name]
        return {"filename": name, "size": len(data), "digests": {"sha256": hashlib.sha256(data).hexdigest()},
                "url": f"https://files.pythonhosted.org/packages/{name}", "yanked": False, "yanked_reason": None}

    def urlopen(self, url, *, timeout):
        if url == INDEX:
            self.record("index")
            rows = self.listings.pop(0) if self.listings else [self.entry(n) for n in self.pypi]
            if rows is None:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            listing = rows if isinstance(rows, dict) else {"info": {"yanked": False}, "urls": rows}
            return io.BytesIO(json.dumps(listing).encode())
        if url.endswith("/provenance"):
            name = url.split("/")[-2]
            assert url == f"https://pypi.org/integrity/muse-inference/{VERSION}/{name}/provenance"
            self.record("integrity", name)
            return io.BytesIO(json.dumps(self.provenance[name]).encode())
        name = url.rsplit("/", 1)[-1]
        assert url == self.entry(name)["url"]
        self.record("read", name)
        return io.BytesIO(self.served_bytes.get(name, self.pypi[name]))


@pytest.fixture
def promotion(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging"))
    import promote_pypi as module

    fake = Registries()
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{VERSION}"\n')
    monkeypatch.setattr(module.release, "ROOT", tmp_path)
    monkeypatch.setattr(module.release, "platforms", lambda: {
        p: {"wheel_tag": t, "workflow": f"{p}.yml", **({"local_version": LOCALS[p]} if p in LOCALS else {})}
        for p, t in TAGS.items()
    })
    for key, value in {
        "GITHUB_EVENT_NAME": "workflow_dispatch", "PUBLISH_TO_PYPI": "true", "GITHUB_REF": REF,
        "GITHUB_SHA": COMMIT, "GITHUB_REPOSITORY": REPO, "GITHUB_WORKFLOW_REF": WORKFLOW,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module.release, "command", fake.command)
    monkeypatch.setattr(module.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setattr(module.time, "sleep", lambda n: fake.record("wait", n))
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("real network")))
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("real command")))
    return module, fake


@pytest.mark.parametrize(("key", "value"), [
    ("PUBLISH_TO_PYPI", None), ("PUBLISH_TO_PYPI", "false"), ("PUBLISH_TO_PYPI", "True"),
    ("GITHUB_EVENT_NAME", "push"), ("GITHUB_EVENT_NAME", None), ("GITHUB_REF", "refs/heads/main"),
    ("GITHUB_REF", "refs/tags/v2"), ("GITHUB_REF", None), ("GITHUB_SHA", "c" * 40),
    ("GITHUB_REPOSITORY", None), ("GITHUB_WORKFLOW_REF", None),
    ("GITHUB_WORKFLOW_REF", WORKFLOW.replace(REF, "refs/heads/main")),
])
def test_invalid_invocation_never_contacts_a_registry(promotion, monkeypatch, key, value):
    module, fake = promotion
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        module.main()
    assert not fake.events


@pytest.mark.parametrize("damage", ["draft", "wrong tag", "missing wheel", "missing sums", "extra", "duplicate"])
def test_invalid_release_listing_blocks_download(promotion, damage):
    module, fake = promotion
    assets = fake.view["assets"]
    if damage == "draft":
        fake.view["isDraft"] = True
    elif damage == "wrong tag":
        fake.view["tagName"] = "v2"
    elif damage.startswith("missing"):
        assets.remove({"name": NAMES["linux"] if damage == "missing wheel" else "SHA256SUMS"})
    else:
        assets.append({"name": "unexpected"} if damage == "extra" else assets[0])
    with pytest.raises(ValueError, match="GitHub Release"):
        module.main()
    assert fake.events == [("view",)]


@pytest.mark.parametrize("damage", ["missing", "extra", "checksum", "wheel bytes", "metadata", "pin", "builder"])
def test_verify_downloaded_github_release_before_pypi(promotion, damage):
    module, fake = promotion
    name = NAMES["linux"]
    if damage == "missing":
        del fake.assets[name]
    elif damage == "extra":
        fake.assets["release.json"] = b"untrusted"
    elif damage == "checksum":
        fake.assets["SHA256SUMS"] = b"bad"
    elif damage == "wheel bytes":
        fake.assets[name] += b"changed after hashing"
    elif damage in {"metadata", "pin"}:
        fake.assets[name] = wheel_bytes("linux", **{"version" if damage == "metadata" else "pin": "wrong"})
    else:
        fake.fail_on = ("builder", name)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        module.main()
    assert ("download",) in fake.events and ("index",) not in fake.events
    assert fake.pypi == {}


@pytest.mark.parametrize("already", [(), ("linux",), ("mac", "linux")])
def test_promote_exact_wheels_and_verify_all_public_bytes(promotion, already):
    module, fake = promotion
    existing = [NAMES[p] for p in already]
    fake.pypi = {n: fake.assets[n] for n in existing}
    missing = [n for n in NAMES.values() if n not in existing]
    if missing:
        # The post-upload listing lags by one read. A new version initially returns 404.
        initial = [fake.entry(n) for n in existing] or None
        fake.listings = [initial, initial]
    module.main()
    expected = [("view",), ("download",), *[("builder", n) for n in NAMES.values()], ("index",)]
    for name in existing:
        expected.extend([("read", name), ("integrity", name), ("provenance", name), ("public signer", name)])
    for name in missing:
        expected.extend([("sign", name), ("signature", name), ("upload", name)])
    if missing:
        expected.extend([("index",), ("wait", 10), ("index",)])
        for name in [*existing, *missing]:
            expected.extend([("read", name), ("integrity", name), ("provenance", name), ("public signer", name)])
    assert fake.events == expected
    assert fake.pypi == {n: fake.assets[n] for n in NAMES.values()}


@pytest.mark.parametrize("damage", ["extra", "duplicate", "index sha", "index size", "cdn sha", "cdn size", "provenance"])
def test_preflight_rejects_conflicts_before_sign_or_upload(promotion, damage):
    module, fake = promotion
    name = NAMES["linux"]  # The missing wheel comes first; a one-pass publisher would write it.
    fake.pypi[name] = fake.assets[name]
    entry = fake.entry(name)
    rows = [entry]
    if damage == "extra":
        rows.append({"filename": "unexpected.tar.gz"})
    elif damage == "duplicate":
        rows.append(entry)
    elif damage == "index sha":
        entry["digests"]["sha256"] = "0" * 64
    elif damage == "index size":
        entry["size"] += 1
    elif damage.startswith("cdn"):
        fake.served_bytes[name] = b"x" * (len(fake.pypi[name]) if damage == "cdn sha" else 1)
    else:
        fake.fail_on = ("provenance", name)
    fake.listings = [rows]
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        module.main()
    assert not any(e[0] in {"sign", "upload"} for e in fake.events)


@pytest.mark.parametrize("damage", ["extra", "bytes", "provenance", "index timeout"])
def test_post_upload_readback_fails_closed_without_republishing(promotion, damage):
    module, fake = promotion
    name = NAMES["linux"]
    if damage == "extra":
        fake.listings = [None, [{"filename": "extra.tar.gz"}]]
    elif damage == "bytes":
        fake.served_bytes[name] = b"corrupt"
    elif damage == "provenance":
        fake.fail_on = ("provenance", name)
    else:
        fake.listings = [None] * (module.INDEX_ATTEMPTS + 1)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        module.main()
    assert [e[1] for e in fake.events if e[0] == "upload"] == list(NAMES.values())
    if damage == "index timeout":
        assert fake.events.count(("wait", 10)) == module.INDEX_ATTEMPTS - 1


@pytest.mark.parametrize("phase", ["partial retry", "complete retry", "post-upload"])
@pytest.mark.parametrize("scope", ["release", "file"])
def test_yanked_release_never_counts_as_promoted(promotion, phase, scope):
    module, fake = promotion
    names = [NAMES["linux"]] if phase == "partial retry" else list(NAMES.values())
    fake.pypi = {name: fake.assets[name] for name in names}
    listing = {"info": {"yanked": False}, "urls": [fake.entry(name) for name in names]}
    row = listing["info"] if scope == "release" else listing["urls"][-1]
    row.update(yanked=True, yanked_reason="withdrawn by maintainer")
    fake.listings = [listing]
    if phase == "post-upload":
        fake.pypi.clear()
        fake.listings.insert(0, None)
    with pytest.raises(ValueError, match="yanked: withdrawn by maintainer"):
        module.main()
    writes = [e for e in fake.events if e[0] in {"sign", "upload"}]
    assert writes == ([(action, n) for n in names for action in ("sign", "upload")]
                      if phase == "post-upload" else [])
    assert not any(e[0] == "read" for e in fake.events)


@pytest.mark.parametrize("flag", [None, "false"])
def test_unknown_file_yank_status_fails_closed(promotion, flag):
    module, fake = promotion
    name = NAMES["linux"]
    fake.pypi[name] = fake.assets[name]
    row = fake.entry(name)
    if flag is None:
        del row["yanked"]
    else:
        row["yanked"] = flag
    fake.listings = [[row]]
    with pytest.raises(ValueError, match="no valid yanked status"):
        module.main()
    assert not any(e[0] in {"sign", "upload"} for e in fake.events)


@pytest.mark.parametrize("post_upload", [False, True])
@pytest.mark.parametrize("damage", ["other workflow", "other tag", "only build attestation", "no bundles"])
def test_require_tagged_publish_attestation_from_index(promotion, post_upload, damage):
    module, fake = promotion
    name = NAMES["linux"]
    if not post_upload:
        fake.pypi[name] = fake.assets[name]
    if damage == "other workflow":
        fake.provenance[name] = hosted_provenance(WORKFLOW.replace("wheel.yml", "other.yml"))
    elif damage == "other tag":
        fake.provenance[name] = hosted_provenance(WORKFLOW.replace(TAG, "v1.0"))
    elif damage == "only build attestation":
        fake.provenance[name] = hosted_provenance(predicate_type="https://slsa.dev/provenance/v1")
    else:
        fake.provenance[name]["attestation_bundles"] = []
    if damage.startswith("other"):
        with pytest.raises(subprocess.CalledProcessError):
            module.main()
        assert ("public signer", name) in fake.events
    else:
        with pytest.raises(ValueError, match="No PyPI publish attestation"):
            module.main()
    assert ("provenance", name) in fake.events  # Repository verification alone succeeded.
    writes = [e for e in fake.events if e[0] in {"sign", "upload"}]
    assert writes == ([(action, n) for n in NAMES.values() for action in ("sign", "upload")]
                      if post_upload else [])


def test_failed_local_signature_verification_never_uploads(promotion):
    module, fake = promotion
    fake.fail_on = ("signature", NAMES["mac"])
    with pytest.raises(subprocess.CalledProcessError):
        module.main()
    assert fake.pypi == {}


@pytest.fixture
def github_only(monkeypatch):
    """A GitHub-only ROCm wheel that shares the Linux wheel tag under a local version."""
    monkeypatch.setitem(TAGS, "rocm", TAGS["linux"])
    monkeypatch.setitem(LOCALS, "rocm", "rocm10.0")
    monkeypatch.setitem(NAMES, "rocm", f"muse_inference-{VERSION}+rocm10.0-{TAGS['linux']}.whl")


@pytest.fixture
def github_only_promotion(github_only, promotion):
    return promotion


def test_github_only_wheel_is_verified_but_never_uploaded(github_only_promotion):
    module, fake = github_only_promotion
    fake.listings = [None, None]
    module.main()
    rocm = NAMES["rocm"]
    assert ("download",) in fake.events and ("builder", rocm) in fake.events
    assert not [event for event in fake.events if event[1:] == (rocm,) and event[0] != "builder"]
    assert fake.pypi == {NAMES[p]: fake.assets[NAMES[p]] for p in ("mac", "linux")}


def test_github_only_wheel_on_pypi_blocks_promotion(github_only_promotion):
    module, fake = github_only_promotion
    fake.pypi = {NAMES["rocm"]: fake.assets[NAMES["rocm"]]}
    with pytest.raises(ValueError, match="Unexpected or duplicate PyPI file"):
        module.main()
    assert not [event for event in fake.events if event[0] in {"sign", "upload"}]
