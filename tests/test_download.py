"""CLI download behavior with mocked Hub calls; no model weights are transferred."""

import importlib
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from muse_inference import catalog as model_catalog
from muse_inference import download, glimmer, runtime
from muse_inference.cli import main


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(download.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(download.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    state = tmp_path / "data" / "default-model"
    monkeypatch.setattr(download, "default_model_file", lambda: state)
    snapshot = tmp_path / "cache" / "snapshots" / ("a" * 40)
    monkeypatch.setattr(download, "snapshot_download", Mock(side_effect=LocalEntryNotFoundError("not cached")))

    payloads = {}

    def fetch(repo_id, filename, revision, force_download=False):
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads.get(filename, b"downloaded"))
        return str(path)

    api = Mock()
    info = SimpleNamespace(sha="a" * 40, siblings=[])
    api.model_info.return_value = info
    monkeypatch.setattr(download, "HfApi", lambda: api)
    fetch = Mock(side_effect=fetch)
    monkeypatch.setattr(download, "hf_hub_download", fetch)
    return SimpleNamespace(state=state, snapshot=snapshot, api=api, info=info, fetch=fetch, payloads=payloads)


def files(hub, *names):
    hub.info.siblings = [SimpleNamespace(rfilename=name, size=100) for name in names]


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    path = tmp_path / "models.yaml"
    path.write_text("""
"2.0":
  default_variant: text-solo
  variants:
    text-solo:
      darwin-arm64:
        repo_id: owner/repo
        revision: v2
        directory: "."
    text-image:
      darwin-arm64:
        repo_id: owner/repo
        revision: v2
        directory: "./vision/"
""")
    monkeypatch.setattr(model_catalog, "resource_path", lambda name: path)


@pytest.mark.parametrize(
    ("variant", "dflash"),
    [
        (f"muse-glimmer-k-quant-{quant}-128K-text-{mode}-metal", mode != "solo")
        for quant in ("17G", "dynamic")
        for mode in ("dflash2", "dflash", "solo")
    ],
)
def test_pull_then_serve_uses_downloaded_model(hub, monkeypatch, capsys, variant, dflash):
    folder = variant
    filename = f"{folder}/{folder}.pte"
    files(hub, filename, "other/model.pte", "README.md", "tokenizer.json")
    assert main(["pull", "glimmer_1_0", "--variant", variant]) == 0
    output = capsys.readouterr().out
    assert f"Selected artifact: {folder}.pte" in output
    assert f"Location: {hub.snapshot / filename}" in output
    assert "Run muse-inference serve" in output
    assert "SocialLocalMobile" not in output
    model = hub.snapshot / filename
    assert download.default_model().path == model
    assert download.default_model().dflash is dflash
    hub.api.model_info.assert_called_once()
    assert hub.api.model_info.call_args.args == (
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
    )
    # Catalog entries must pin an immutable snapshot, not a moving branch.
    revision = hub.api.model_info.call_args.kwargs["revision"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    hub.fetch.assert_called_once_with(
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
        filename,
        revision=hub.info.sha,
        force_download=False,
    )

    # A new invocation serves offline, without fetching metadata or downloading.
    hub.api.model_info.side_effect = AssertionError("serve must not contact the Hub")
    hub.fetch.side_effect = AssertionError("serve must not download")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model
    assert serve.call_args.args[1].dflash is dflash


@pytest.mark.parametrize("quant,explicit", [("17G", False), ("17G", True), ("dynamic", True)])
def test_image_dflash2_metal_pull_and_offline_serve(hub, monkeypatch, capsys, quant, explicit, vision_pte):
    # Intentionally use the shipped catalog, not the synthetic 'vision' catalog.
    variant = f"muse-glimmer-k-quant-{quant}-128K-text-image-dflash2-metal"
    repo = "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"
    source = download._model_source("1.0", variant)
    revision = source.revision
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    assert source.files == [f"{variant}.pte", "pos_embed.bin"]
    names = [f"{variant}/{name}" for name in source.files]
    hub.payloads[names[0]] = vision_pte
    hub.info.sha = revision
    files(hub, *names, "other/export.pte", "other/pos_embed.bin", f"{variant}/provenance.json")

    pull = ["pull", "glimmer_1_0"]
    if explicit:
        pull.extend(["--variant", variant])
    assert main(pull) == 0
    hub.api.model_info.assert_called_once_with(repo, revision=revision, files_metadata=True)
    assert hub.fetch.call_args_list == [
        call(repo, name, revision=revision, force_download=False) for name in names
    ]
    model = hub.snapshot / names[0]
    assert download.default_model() == download.PulledModel(
        path=model, dflash=True, files=source.files, model_id="muse-glimmer-30B",
        tokenizer="tokenizers/glimmer_1_0", worker="muse_glimmer_batching_worker", tool_parser="atem",
        reasoning_efforts=["low", "medium", "high"],
    )

    hub.state.unlink()  # Fresh offline selection, not just the previous default.
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    hub.api.model_info.side_effect = AssertionError("cached selection must be offline")
    hub.fetch.side_effect = AssertionError("must not re-download either file")
    assert main(pull) == 0
    download.snapshot_download.assert_called_with(repo, revision=revision, local_files_only=True)
    assert main(["pull", "glimmer_1_0", "--list"]) == 0
    listing = capsys.readouterr().out
    recommended = " [recommended]" if quant == "17G" else ""
    assert f"{variant}{recommended} [downloaded] [selected]" in listing
    assert "muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal [recommended]" in listing

    # Metal's global fallback is already True. Set it False so ignoring the
    # catalog's saved decoding mode cannot accidentally pass this check.
    from muse_inference import config

    defaults = config.load_defaults() | {"dflash": False}
    monkeypatch.setattr(config, "load_defaults", lambda: defaults.copy())
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    assert chosen == model and settings.dflash
    options = runtime.server_options(chosen, settings)
    assert "--dflash" in options
    assert options[options.index("--pos-embed-path") + 1] == str(model.with_name("pos_embed.bin"))

    model.with_name("pos_embed.bin").unlink()
    assert main(["pull", "glimmer_1_0", "--list"]) == 0
    assert f"{variant}{recommended} [incomplete]" in capsys.readouterr().out


@pytest.mark.parametrize("quant,mode", [
    ("17G", "131056-text-image-dflash2"),
    ("17G", "131056-text-dflash2"), ("dynamic", "131056-text-dflash2"),
    ("17G", "128K-text-solo"), ("dynamic", "128K-text-solo"),
])
def test_linux_1_0_pull_then_serve(hub, monkeypatch, capsys, quant, mode, vision_pte):
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    image = mode == "131056-text-image-dflash2"
    dflash = mode.endswith("-dflash2")
    folder = f"muse-glimmer-k-quant-{quant}-{mode}-cuda"
    filenames = [f"{folder}/{folder}.pte", f"{folder}/aoti_cuda_blob.ptd"]
    if image:
        filenames.append(f"{folder}/pos_embed.bin")
        hub.payloads[filenames[0]] = vision_pte
    files(hub, *filenames)
    assert main(["pull", "--list", "1.0"]) == 0
    listing = capsys.readouterr().out
    assert "muse-glimmer-k-quant-17G-131056-text-image-dflash2-cuda [recommended]" in listing
    assert listing.count("[recommended]") == 1 and "-metal" not in listing
    args = ["pull", "glimmer_1_0"] if image else ["pull", "glimmer_1_0", "--variant", folder]
    assert main(args) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == filenames
    hub.api.model_info.assert_called_once_with(
        "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE",
        revision="e3435c6b16020247c7b49f40527392b3667851e8" if image else "59b51f6dac8f13920ef8fef494210dc1da2339bc",
        files_metadata=True,
    )
    model = hub.snapshot / filenames[0]
    selected = download.PulledModel(
        path=model, dflash=dflash, context=131056 if dflash else None, files=[name.split("/")[-1] for name in filenames],
        model_id="muse-glimmer-30B", tokenizer="tokenizers/glimmer_1_0", worker="muse_glimmer_batching_worker", tool_parser="atem",
        reasoning_efforts=["low", "medium", "high"],
    )
    assert download.default_model() == selected

    hub.state.unlink()
    download.snapshot_download.side_effect = None
    download.snapshot_download.return_value = str(hub.snapshot)
    hub.api.model_info.side_effect = AssertionError("offline pull must use the cached export")
    hub.fetch.side_effect = AssertionError("offline pull must not redownload model files")
    assert main(args) == 0
    assert download.default_model() == selected
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    options = runtime.server_options(chosen, settings)
    assert chosen == model
    assert ("--dflash" in options) is dflash
    if dflash:
        assert options[options.index("--dflash-n-draft") + 1] == "7"
    assert options[options.index("--max-context") + 1] == ("131056" if dflash else "131072")
    assert options[options.index("--data-path") + 1] == str(model.with_name("aoti_cuda_blob.ptd"))
    assert ("--pos-embed-path" in options) is image
    if image:
        position_table = model.with_name("pos_embed.bin")
        assert options[options.index("--pos-embed-path") + 1] == str(position_table)
        position_table.unlink()
        assert main(["pull", "glimmer_1_0", "--list"]) == 0
        assert f"{folder} [recommended] [incomplete]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("system", "machine", "variant", "repo", "directory"),
    [
        ("Darwin", "arm64", None, "vision", "vision-metal"),
        ("Darwin", "arm64", "text-solo", "mac", "apple-metal"),
        ("Linux", "x86_64", None, "linux", "cpu"),
        ("Linux", "x86_64", "text-solo", "linux", "cpu"),
    ],
)
def test_model_catalog_selects_variant_and_platform_location(
    hub, monkeypatch, tmp_path, system, machine, variant, repo, directory
):
    catalog = tmp_path / "models.yaml"
    catalog.write_text("""
"2.0":
  backends:
    metal:
      platform: darwin-arm64
      default_variant: text-image
      variants:
        text-solo: {repo_id: owner/mac, revision: mac-v2, directory: apple-metal}
        text-image: {repo_id: owner/vision, revision: vision-v2, directory: vision-metal}
    cuda:
      platform: linux-x86_64
      default_variant: text-solo
      variants:
        text-solo: {repo_id: owner/linux, revision: linux-v2, directory: cpu}
""")
    monkeypatch.setattr(model_catalog, "resource_path", lambda name: catalog)
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    files(
        hub,
        "apple-metal/model.pte",
        "cpu/model.pte",
        "cpu/aoti_cuda_blob.ptd",
        "vision-metal/model.pte",
        "vision-metal/pos_embed.bin",
    )

    args = ["pull", "2.0"]
    if variant is not None:
        args.extend(["--variant", variant])
    assert main(args) == 0
    hub.api.model_info.assert_called_once_with(
        f"owner/{repo}", revision=f"{repo}-v2", files_metadata=True
    )
    assert download.default_model().path == hub.snapshot / directory / "model.pte"
    expected = [
        call(f"owner/{repo}", f"{directory}/model.pte", revision=hub.info.sha, force_download=False)
    ]
    if directory in {"cpu", "vision-metal"}:
        companion = "aoti_cuda_blob.ptd" if directory == "cpu" else "pos_embed.bin"
        expected.append(
            call(
                f"owner/{repo}", f"{directory}/{companion}",
                revision=hub.info.sha, force_download=False,
            )
        )
    assert hub.fetch.call_args_list == expected
    if system == "Linux" and variant is None:
        serve = Mock()
        monkeypatch.setattr(runtime, "serve", serve)
        hub.api.model_info.side_effect = AssertionError("serve must use the selected snapshot offline")
        assert main(["serve"]) == 0
        model, settings = serve.call_args.args
        assert model == hub.snapshot / "cpu/model.pte"
        assert settings.dflash is False
        options = runtime.server_options(model, settings)
        assert options[options.index("--backend") + 1] == "cuda"
        assert options[options.index("--data-path") + 1] == str(model.with_name("aoti_cuda_blob.ptd"))


@pytest.mark.parametrize(
    ("version", "system", "machine", "message"),
    [
        ("9.9", "Darwin", "arm64", "Unknown model '9.9'. Available models: glimmer_1_0"),
        ("1.0", "Darwin", "x86_64", "not supported on this platform (darwin-x86_64)"),
        ("1.0", "Linux", "aarch64", "not supported on this platform (linux-aarch64)"),
        ("1.0", "Windows", "AMD64", "not supported on this platform (windows-amd64)"),
    ],
)
def test_invalid_model_version_does_not_contact_hub_or_change_default(
    hub, monkeypatch, capsys, version, system, machine, message
):
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", version]) == 1
    assert message in capsys.readouterr().err
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize(
    "repo_id", ["owner/repo", "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"]
)
@pytest.mark.parametrize("variant", [None, "text-solo"])
def test_repository_id_is_rejected_before_contacting_hub(hub, capsys, repo_id, variant):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    args = ["pull", repo_id]
    if variant is not None:
        args.extend(["--variant", variant])
    assert main(args) == 1
    error = capsys.readouterr().err
    assert f"Unknown model {repo_id!r}" in error
    assert "Available models: glimmer_1_0" in error
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("variant", ["missing", "unknown-folder"])
def test_invalid_model_version_variant_lists_folder_names_without_downloading(hub, capsys, variant):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", "glimmer_1_0", "--variant", variant]) == 1
    error = capsys.readouterr().err
    assert f"Unknown variant {variant!r}" in error
    assert "Available variants: " in error
    assert "muse-glimmer-k-quant-17G-128K-text-dflash-metal" in error
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("entrypoint", ["api", "cli"])
def test_pull_forces_selected_export_only_when_requested(hub, catalog, force, entrypoint):
    files(hub, "solo/model.pte", "vision/model.pte", "vision/pos_embed.bin", "other.bin")
    if entrypoint == "api":
        if force:
            model = download.pull("2.0", "text-image", force=True)
        else:
            model = download.pull("2.0", "text-image")
        assert model == hub.snapshot / "vision/model.pte"
    else:
        args = ["pull", "2.0", "--variant", "text-image"]
        if force:
            args.append("--force")
        assert main(args) == 0
    assert download.default_model().path == hub.snapshot / "vision/model.pte"
    assert hub.fetch.call_args_list == [
        call("owner/repo", "vision/model.pte", revision=hub.info.sha, force_download=force),
        call("owner/repo", "vision/pos_embed.bin", revision=hub.info.sha, force_download=force),
    ]


@pytest.mark.parametrize(
    ("names", "variant", "message"),
    [
        (["README.md"], None, "No .pte or .ptn files"),
        (["a/model.pte", "b/model.pte"], None, "No .pte or .ptn files"),
        (["model.pte"], "text-image", "No .pte or .ptn files"),
        (["a.pte", "b.pte"], None, "multiple .pte or .ptn files"),
        (["a.pte", "a.ptn"], None, "multiple .pte or .ptn files"),
        (["vision/first.pte", "vision/second.pte"], "text-image", "multiple .pte or .ptn files"),
    ],
)
def test_invalid_selection_does_not_download_or_change_default(
    hub, catalog, names, variant, message
):
    files(hub, *names)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(ValueError, match=message):
        download.pull("2.0", variant)
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("failure_at", ["metadata", "model", "positions"])
@pytest.mark.parametrize("transport", ["httpx", "httpx2"])
def test_download_failure_preserves_previous_default(hub, catalog, failure_at, capsys, transport):
    if importlib.util.find_spec(transport) is None:
        pytest.skip(f"{transport} is not installed with this Hub version")
    files(hub, "model.pte", "pos_embed.bin")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    error = importlib.import_module(transport).ConnectError("connection lost")
    if failure_at == "metadata":
        hub.api.model_info.side_effect = error
    elif failure_at == "model":
        hub.fetch.side_effect = error
    else:
        hub.fetch.side_effect = [str(hub.snapshot / "model.pte"), error]
    assert main(["pull", "2.0"]) == 1
    assert "connection lost" in capsys.readouterr().err
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("failure_at", ["model", "positions"])
def test_forced_download_reports_underlying_hub_error(hub, catalog, failure_at, capsys):
    files(hub, "model.pte", "pos_embed.bin")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    error = ValueError("Force download failed due to the above error.")
    error.__cause__ = HfHubHTTPError(
        "403 Forbidden: access denied",
        response=httpx.Response(403, request=httpx.Request("HEAD", "https://example.com/model.pte")),
    )
    hub.fetch.side_effect = (
        error if failure_at == "model" else [str(hub.snapshot / "model.pte"), error]
    )

    assert main(["pull", "2.0", "--force"]) == 1
    message = capsys.readouterr().err
    assert "Could not download 2.0: 403 Forbidden: access denied" in message
    assert "above error" not in message
    assert hub.state.read_text() == "/previous/model.pte\n"
    assert list(hub.state.parent.iterdir()) == [hub.state]


def test_cancelled_pull_preserves_previous_default(hub, catalog):
    files(hub, "model.pte")
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    hub.fetch.side_effect = KeyboardInterrupt
    assert main(["pull", "2.0"]) == 130
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_latest_pull_replaces_default(hub, catalog):
    files(hub, "first.pte")
    download.pull("2.0")
    files(hub, "vision/second.pte")
    selected = download.pull("2.0", "text-image")
    assert download.default_model().path == selected
    assert list(hub.state.parent.iterdir()) == [hub.state]


@pytest.mark.parametrize(("source", "kind"), [("cli", "file"), ("config", "directory")])
def test_explicit_model_overrides_pulled_default(hub, catalog, tmp_path, monkeypatch, source, kind):
    files(hub, "model.pte")
    downloaded = download.pull("2.0")
    hub.state.write_text(download.PulledModel(path=downloaded, dflash=False).model_dump_json())
    selected = tmp_path / "local.pte"
    selected.write_bytes(b"local")
    path = selected if kind == "file" else selected.parent
    args = ["serve"]
    if source == "cli":
        args.extend(["--model", str(path)])
    else:
        config = tmp_path / "config.toml"
        config.write_text(f'model = "{path}"\n')
        args.extend(["--config", str(config)])
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(args) == 0
    assert serve.call_args.args[0] == selected
    assert serve.call_args.args[1].dflash is True
    assert download.default_model().path == downloaded


def test_deleted_download_has_recovery_hint(hub, catalog, capsys):
    files(hub, "model.pte")
    download.pull("2.0").unlink()
    assert main(["serve"]) == 1
    error = capsys.readouterr().err
    assert "muse-inference pull --list" in error
    assert "--model /path/to/model.pte" in error


def test_snapshot_symlink_is_preserved_for_vision(hub, catalog, tmp_path):
    files(hub, "model.pte", "pos_embed.bin")
    hub.snapshot.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.write_bytes(b"model")
    model = hub.snapshot / "model.pte"
    model.symlink_to(blob)
    positions = hub.snapshot / "pos_embed.bin"
    positions.write_bytes(b"positions")
    hub.fetch.side_effect = [str(model), str(positions)]
    download.pull("2.0")
    assert download.default_model().path == model
    assert runtime.resolve_model(hub.snapshot) == model
    assert download.default_model().path.with_name("pos_embed.bin").is_file()


def test_download_size_includes_only_selected_export_and_companions(hub, catalog, capsys):
    hub.info.siblings = [
        SimpleNamespace(rfilename=name, size=size)
        for name, size in {
            "model.pte": 18_000_000_000,
            "vision/model.pte": 19_000_000_000,
            "vision/pos_embed.bin": 100_000_000,
            "tokenizer.json": 28_000_000,
        }.items()
    ]
    assert main(["pull", "2.0", "--variant", "text-image"]) == 0
    assert "Downloading ./vision/ (19.1 GB)" in capsys.readouterr().out
    assert hub.fetch.call_count == 2


@pytest.mark.parametrize("variant", ["text-solo", "text-image"])
def test_root_and_nested_catalog_paths(hub, catalog, variant):
    files(hub, "root.pte", "vision/model.pte")
    model = download.pull("2.0", variant)
    expected = "root.pte" if variant == "text-solo" else "vision/model.pte"
    assert model == hub.snapshot / expected
    hub.fetch.assert_called_once_with("owner/repo", expected, revision=hub.info.sha, force_download=False)


def test_missing_file_sizes_are_not_reported_as_zero(hub, catalog, capsys):
    hub.info.siblings = [
        SimpleNamespace(rfilename="model.pte", size=None),
        SimpleNamespace(rfilename="vision/model.pte", size=100),
    ]
    assert main(["pull", "2.0"]) == 0
    assert "Downloading . (size unknown)" in capsys.readouterr().out
    hub.fetch.assert_called_once_with("owner/repo", "model.pte", revision=hub.info.sha, force_download=False)


def test_empty_default_does_not_select_current_directory(hub, monkeypatch, capsys):
    hub.state.parent.mkdir()
    hub.state.write_text("\n")
    monkeypatch.chdir(hub.state.parent)
    (hub.state.parent / "unselected.pte").write_bytes(b"model")
    assert main(["serve"]) == 1
    assert "muse-inference pull" in capsys.readouterr().err


@pytest.mark.parametrize("override", [None, "cli", "config"])
def test_pulled_dflash_setting_and_explicit_overrides(hub, monkeypatch, tmp_path, override):
    source = download.ModelSource(repo_id="owner/repo", revision="v1", directory=".", dflash=True, context=8192)
    monkeypatch.setattr(download, "_model_source", lambda *args: source)
    files(hub, "model.pte")
    download.pull("1.0")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    args = ["serve"]
    if override == "cli":
        args.extend(["--no-dflash", "--context", "4096"])
    elif override == "config":
        config = tmp_path / "settings.toml"
        config.write_text("dflash = false\ncontext = 4096\n")
        args.extend(["--config", str(config)])
    assert main(args) == 0
    assert serve.call_args.args[1].dflash is (override is None)
    assert serve.call_args.args[1].context == (8192 if override is None else 4096)

    # Pulling a solo checkpoint must reset the mode saved by a previous pull.
    source.dflash = False
    source.context = None
    download.pull("1.0")
    assert main(["serve"]) == 0
    assert serve.call_args.args[1].dflash is False
    assert serve.call_args.args[1].context == 131072


def test_legacy_default_path_still_serves(hub, monkeypatch):
    model = hub.snapshot / "old.pte"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"old model")
    hub.state.parent.mkdir()
    hub.state.write_text(str(model) + "\n")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model
    assert serve.call_args.args[1].dflash is False


@pytest.mark.parametrize("args", [
    [], ["--force"], ["--variant", "text-solo"],
    ["--list", "--remove"], ["--list", "--force"], ["--remove", "--force"],
    ["--list", "--variant", "text-solo"],
    ["--r"], ["--remove", "--variant", "text-solo"],
])
def test_invalid_pull_options_do_not_download_or_remove(hub, args):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(SystemExit) as error:
        main(["pull", *args])
    assert error.value.code == 2
    assert hub.state.read_text() == "/previous/model.pte\n"
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()


@pytest.mark.parametrize("args", [["--help"], ["pull", "--help"], ["serve", "--help"]])
def test_help_is_offline_and_leaves_default_unchanged(hub, capsys, args):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 0
    output = capsys.readouterr().out
    if args[0] == "pull":
        assert all(option in output for option in ("--force", "--list", "--remove", "--variant"))
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


@pytest.mark.parametrize("version", [None, "2.0", "missing"])
def test_list_is_offline_and_can_filter_model_version(hub, tmp_path, monkeypatch, capsys, version):
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text('''
"2.0":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/repo, revision: v2, directory: text}
    cuda-only:
      linux-x86_64: {repo_id: owner/repo, revision: v2, directory: cuda}
"3.0":
  default_variant: vision
  variants:
    vision:
      darwin-arm64: {repo_id: owner/repo, revision: v3, directory: vision}
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    assert main(["pull", "--list", *([version] if version else [])]) == (1 if version == "missing" else 0)
    output = capsys.readouterr()
    if version == "missing":
        assert "Unknown model" in output.err
        assert not output.out
    else:
        assert "text [recommended]" in output.out
        assert "cuda-only" not in output.out
        assert ("vision [recommended]" in output.out) is (version is None)
        assert output.out.startswith("SELECTED MODEL\n")
        assert "Artifact: model.pte [missing]" in output.out
        assert "Location: /previous/model.pte" in output.out
        assert output.out.index("Location:") < output.out.index("Available models")
    hub.api.model_info.assert_not_called()
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_list_on_unsupported_platform(hub, catalog, monkeypatch, capsys):
    monkeypatch.setattr(download.platform, "system", lambda: "Windows")
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "No models available for this platform" in output
    assert "text-solo" not in output
    assert "Artifact: none" in output
    assert not hub.state.exists()
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize("args", [["--list"], ["2.0"]])
def test_invalid_catalog_reports_error_without_traceback(hub, tmp_path, monkeypatch, capsys, args):
    catalog = tmp_path / "bad.yaml"
    catalog.write_text("invalid: [")
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    assert main(["pull", *args]) == 1
    assert "Invalid model catalog" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize(("version", "directory"), [("1.1", "base"), ("1.1-small", "small")])
def test_model_versions_are_exact_catalog_identifiers(hub, tmp_path, monkeypatch, capsys, version, directory):
    catalog = tmp_path / "models.yaml"
    catalog.write_text('''
"1.1":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/base, revision: v1, directory: base}
"1.1-small":
  default_variant: text
  variants:
    text:
      darwin-arm64: {repo_id: owner/small, revision: v1, directory: small}
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    files(hub, "base/model.pte", "small/model.pte")
    assert main(["pull", version]) == 0
    hub.api.model_info.assert_called_once_with(f"owner/{directory}", revision="v1", files_metadata=True)
    assert download.default_model().path == hub.snapshot / directory / "model.pte"
    capsys.readouterr()
    assert main(["pull", version, "--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.strip() for line in lines if line.startswith("  ") and not line.startswith("    ")] == [version]


@pytest.fixture
def cached_export(tmp_path, monkeypatch):
    # Real Hub cache layout, using only tiny files under pytest's temporary directory.
    repo = tmp_path / "cache" / "models--owner--repo"
    snapshot = repo / "snapshots" / ("a" * 40)
    state = tmp_path / "default-model"
    monkeypatch.setattr(download, "default_model_file", lambda: state)

    def add(name, blob_name, revision=snapshot.name, symlink=True):
        path = repo / "snapshots" / revision / name
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = repo / "blobs" / blob_name if symlink else path
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(blob_name.encode())
        if symlink:
            path.symlink_to(blob)
        return path, blob

    return SimpleNamespace(repo=repo, snapshot=snapshot, state=state, add=add)


@pytest.mark.parametrize("symlink", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("companion", ["pos_embed.bin", "aoti_cuda_blob.ptd"])
def test_remove_deletes_export_but_preserves_other_variants_and_shared_blobs(cached_export, legacy, symlink, companion, capsys):
    cache = cached_export
    model, model_blob = cache.add("vision/model.pte", "model", symlink=symlink)
    positions, positions_blob = cache.add(f"vision/{companion}", "positions", symlink=symlink)
    other, other_blob = cache.add("solo/model.pte", "other")
    readme, _ = cache.add("vision/README.md", "readme")
    if symlink:
        shared, _ = cache.add(f"vision/{companion}", "positions", revision="b" * 40)
    cache.state.write_text(str(model) if legacy else download.PulledModel(path=model).model_dump_json())

    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.pte" in capsys.readouterr().out
    assert not cache.state.exists()
    assert not model.exists() and not model.is_symlink()
    assert not positions.exists() and not positions.is_symlink()
    assert not model_blob.exists()
    assert other.read_bytes() == other_blob.read_bytes() == b"other"
    assert readme.read_bytes() == b"readme"
    if symlink:
        assert shared.read_bytes() == positions_blob.read_bytes() == b"positions"
    else:
        assert not positions_blob.exists()


def test_remove_does_not_delete_local_model_outside_cache(cached_export, tmp_path, capsys):
    model = tmp_path / "local.pte"
    model.write_bytes(b"local weights")
    cached_export.state.write_text(str(model))
    assert main(["pull", "--remove"]) == 1
    assert "not in a Hugging Face model cache" in capsys.readouterr().err
    assert model.read_bytes() == b"local weights"
    assert cached_export.state.read_text() == str(model)


def test_remove_rejects_cache_link_to_external_file(cached_export, tmp_path, capsys):
    cache = cached_export
    model, _ = cache.add("model.pte", "model")
    outside = tmp_path / "outside.pte"
    outside.write_bytes(b"unrelated weights")
    model.unlink()
    model.symlink_to(outside)
    cache.state.write_text(str(model))
    assert main(["pull", "--remove"]) == 1
    assert "outside its blob directory" in capsys.readouterr().err
    assert outside.read_bytes() == b"unrelated weights"
    assert model.is_symlink() and cache.state.exists()


def test_remove_failure_keeps_default(cached_export, monkeypatch, capsys):
    from huggingface_hub import DeleteCacheStrategy

    model, _ = cached_export.add("model.pte", "model")
    cached_export.state.write_text(str(model))
    monkeypatch.setattr(DeleteCacheStrategy, "execute", Mock(side_effect=PermissionError("denied")))
    assert main(["pull", "--remove"]) == 1
    assert "denied" in capsys.readouterr().err
    assert model.exists() and cached_export.state.read_text() == str(model)


def test_remove_without_default_has_nothing_to_do(hub, capsys):
    assert main(["pull", "--remove"]) == 0
    assert "Nothing to remove" in capsys.readouterr().out
    assert not hub.state.exists()
    hub.api.model_info.assert_not_called()


def test_remove_clears_stale_selection_when_cache_was_deleted(cached_export):
    cache = cached_export
    cache.state.write_text(str(cache.snapshot / "missing.pte"))
    assert main(["pull", "--remove"]) == 0
    assert not cache.state.exists()


def test_remove_preserves_a_new_default_selected_during_deletion(cached_export, monkeypatch):
    from huggingface_hub import DeleteCacheStrategy

    cache = cached_export
    model, _ = cache.add("model.pte", "model")
    other, _ = cache.add("other/model.pte", "other")
    cache.state.write_text(str(model))
    execute = DeleteCacheStrategy.execute

    def select_another_model(strategy):
        cache.state.write_text(str(other))
        execute(strategy)

    monkeypatch.setattr(DeleteCacheStrategy, "execute", select_another_model)
    assert main(["pull", "--remove"]) == 0
    assert not model.exists()
    assert other.exists() and download.default_model().path == other


@pytest.fixture
def local_models(cached_export, monkeypatch):
    cache = cached_export
    catalog = cache.state.with_name("models.yaml")
    catalog.write_text(f'''
"1.1-small":
  default_variant: solo
  variants:
    solo:
      darwin-arm64:
        repo_id: owner/repo
        revision: {'a' * 40}
        directory: solo
        files: [model.pte]
    vision:
      darwin-arm64:
        repo_id: owner/repo
        revision: {'a' * 40}
        directory: vision
        files: [model.pte, pos_embed.bin]
''')
    monkeypatch.setattr(model_catalog, "resource_path", lambda _: catalog)
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(download.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(download.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    cache.solo, cache.solo_blob = cache.add("solo/model.pte", "solo")
    cache.vision, _ = cache.add("vision/model.pte", "vision")
    cache.positions, _ = cache.add("vision/pos_embed.bin", "positions")
    cache.local = Mock(return_value=str(cache.snapshot))
    monkeypatch.setattr(download, "snapshot_download", cache.local)
    cache.api = Mock()
    cache.api.model_info.side_effect = httpx.ConnectError("offline")
    monkeypatch.setattr(download, "HfApi", lambda: cache.api)
    cache.fetch = Mock(side_effect=AssertionError("must not download cached files"))
    monkeypatch.setattr(download, "hf_hub_download", cache.fetch)
    return cache


def test_switch_list_and_targeted_remove_work_offline(local_models, capsys):
    cache = local_models
    assert main(["pull", "1.1-small"]) == 0
    assert download.default_model().path == cache.solo
    assert main(["pull", "1.1-small", "--variant", "vision"]) == 0
    assert download.default_model().path == cache.vision
    capsys.readouterr()
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "solo [recommended] [downloaded]" in output
    assert "vision [downloaded] [selected]" in output
    assert str(cache.solo) in output and str(cache.vision) in output
    assert main(["pull", "1.1-small", "--variant", "solo", "--remove"]) == 0
    assert not cache.solo.exists() and not cache.solo_blob.exists()
    assert download.default_model().path == cache.vision
    assert cache.vision.exists() and cache.positions.exists()
    assert main(["pull", "--remove"]) == 0
    assert not cache.vision.exists() and not cache.positions.exists()
    assert download.default_model() is None
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()
    assert all(call.kwargs["local_files_only"] for call in cache.local.call_args_list)


@pytest.mark.parametrize("force", [False, True])
def test_incomplete_or_forced_download_needs_network_and_preserves_selection(local_models, capsys, force):
    cache = local_models
    assert main(["pull", "1.1-small"]) == 0
    if not force:
        cache.positions.unlink()
        assert main(["pull", "--list"]) == 0
        assert "vision [incomplete]" in capsys.readouterr().out
    args = ["pull", "1.1-small", "--variant", "vision"] + (["--force"] if force else [])
    assert main(args) == 1
    assert "offline" in capsys.readouterr().err
    assert download.default_model().path == cache.solo
    cache.api.model_info.assert_called_once()


def test_partial_removal_can_be_retried_without_leaking_payload(cached_export, monkeypatch, capsys):
    cache = cached_export
    model, blob = cache.add("model.pte", "weights")
    cache.state.write_text(str(model))
    original = os.remove

    def denied(path, *args, **kwargs):
        if path == blob:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "remove", denied)
        assert main(["pull", "--remove"]) == 1
    assert "retry removal" in capsys.readouterr().err
    assert blob.exists() and model.is_symlink() and cache.state.exists()
    assert main(["pull", "--remove"]) == 0
    assert not blob.exists() and not model.is_symlink() and not cache.state.exists()


def test_removal_handles_aliases_without_deleting_shared_data(cached_export, tmp_path):
    cache = cached_export
    model, blob = cache.add("model.pte", "weights")
    other, _ = cache.add("other/model.pte", "weights")
    alias = tmp_path / "cache-alias"
    alias.symlink_to(cache.repo.parent, target_is_directory=True)
    model.unlink()
    model.symlink_to(alias / cache.repo.name / "blobs" / blob.name)
    cache.state.write_text(str(alias / cache.repo.name / "snapshots" / cache.snapshot.name / "model.pte"))
    assert main(["pull", "--remove"]) == 0
    assert not model.is_symlink()
    assert other.read_bytes() == blob.read_bytes() == b"weights"


def test_remove_cleans_broken_snapshot_link(cached_export):
    model, blob = cached_export.add("model.pte", "weights")
    cached_export.state.write_text(str(model))
    blob.unlink()
    assert main(["pull", "--remove"]) == 0
    assert not model.is_symlink() and not cached_export.state.exists()


def test_corrupt_selection_can_be_listed_and_reset_without_deleting_models(local_models, capsys):
    cache = local_models
    cache.state.write_text("{broken")
    assert main(["pull", "--list"]) == 0
    output = capsys.readouterr().out
    assert "selection is invalid" in output
    assert "solo [recommended] [downloaded]" in output
    assert main(["pull", "--remove"]) == 0
    assert "No model files were removed" in capsys.readouterr().out
    assert cache.solo.exists() and cache.vision.exists() and not cache.state.exists()


def test_pull_follows_explicit_alias_target(local_models, capsys, monkeypatch):
    import yaml

    cache = local_models
    catalog = cache.state.with_name("models.yaml")
    variant = yaml.safe_load(catalog.read_text())["1.1-small"]
    releases = {"glimmer": "glimmer_1_0", "glimmer_1_0": variant}
    catalog.write_text(yaml.safe_dump(releases))
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().model_id == "glimmer_1_0"

    releases["glimmer_1_5"] = {
        **variant, "default_variant": "vision",
        "serving": {"tokenizer": "tokenizers/fixture", "tool_parser": "fixture", "worker": "fixture_worker"},
    }
    catalog.write_text(yaml.safe_dump(releases))
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().model_id == "glimmer_1_0"

    releases["glimmer"] = "glimmer_1_5"
    catalog.write_text(yaml.safe_dump(releases))
    assert download.default_model().path == cache.solo
    capsys.readouterr()
    assert main(["pull", "glimmer", "--list"]) == 0
    listing = capsys.readouterr().out
    assert "glimmer_1_5 (aliases: glimmer)" in listing and "glimmer_1_0" not in listing
    assert download.default_model().model_id == "glimmer_1_0"
    assert main(["pull", "glimmer"]) == 0
    selected = download.default_model()
    assert (selected.path, selected.model_id, selected.tokenizer, selected.tool_parser) == (
        cache.vision, "glimmer_1_5", "tokenizers/fixture", "fixture",
    )
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    options = runtime.server_options(*serve.call_args.args)
    assert options[options.index("--model-id") + 1] == "glimmer_1_5"
    assert options[options.index("--tool-parser") + 1] == "fixture"
    assert options[options.index("--hf-tokenizer") + 1].endswith("/tokenizers/fixture")
    assert options[options.index("--worker-bin") + 1].endswith("/_native/fixture_worker")
    assert main(["pull", "glimmer_1_0"]) == 0
    assert download.default_model().path == cache.solo
    assert main(["pull", "glimmer", "--remove"]) == 0
    assert cache.solo.exists() and not cache.vision.exists()
    assert download.default_model().model_id == "glimmer_1_0"
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()


@pytest.mark.parametrize(("backend", "system", "machine"), [("metal", "Darwin", "arm64"), ("cuda", "Linux", "x86_64")])
def test_staged_glimmer_profile_survives_release_cutover(local_models, monkeypatch, capsys, backend, system, machine):
    import yaml
    from muse_inference.resources import resource_path

    cache = local_models
    path = cache.state.with_name("models.yaml")  # fixture copy only; use the actual packaged profiles
    data = yaml.safe_load(resource_path("models.yaml").read_text())
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)

    def export(folder):
        names = ["model.pte"]
        if backend == "cuda":
            names.append("aoti_cuda_blob.ptd")
            cache.add(f"{folder}/aoti_cuda_blob.ptd", f"weights-{folder}")
        return {backend: {"platform": f"{system.lower()}-{machine}", "default_variant": folder, "variants": {
            folder: {"repo_id": "owner/repo", "revision": cache.snapshot.name, "directory": folder, "files": names},
        }}}

    data["glimmer"] = "glimmer_1_0"
    data["glimmer_1_0"]["backends"] = export("solo")
    data["glimmer_1_5"]["backends"] = {}
    path.write_text(yaml.safe_dump(data))
    assert main(["pull", "glimmer"]) == 0
    saved = cache.state.read_bytes()
    cache.local.reset_mock()
    assert main(["pull", "1.5"]) == 1
    assert "No downloadable checkpoint exports" in capsys.readouterr().err
    assert cache.state.read_bytes() == saved
    cache.local.assert_not_called()
    assert main(["pull", "--list"]) == 0
    assert "glimmer_1_5" not in capsys.readouterr().out

    data["glimmer_1_5"]["backends"] = export("vision")
    data["glimmer"] = "glimmer_1_5"
    path.write_text(yaml.safe_dump(data))
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0  # Installing the new catalog alone must not change the selected tokenizer.
    assert serve.call_args.args[0] == cache.solo
    assert serve.call_args.args[1].tokenizer == "tokenizers/glimmer_1_0"
    assert main(["pull", "glimmer"]) == 0
    assert download.default_model().tokenizer == "tokenizers/glimmer_1_5"
    assert main(["serve"]) == 0
    chosen, settings = serve.call_args.args
    assert (chosen, settings.model_id) == (cache.vision, "glimmer_1_5")
    assert settings.reasoning_efforts == ["low", "medium", "high", "xhigh"]
    folder = resource_path("tokenizers/glimmer_1_5")
    options = runtime.server_options(chosen, settings)
    assert options[options.index("--tokenizer-path") + 1] == str(folder / "tokenizer.json")
    assert options[options.index("--hf-tokenizer") + 1] == str(folder)
    assert main(["pull", "1.0"]) == 0 and download.default_model().tokenizer == "tokenizers/glimmer_1_0"
    cache.api.model_info.assert_not_called()
    cache.fetch.assert_not_called()


def test_unknown_alias_target_reports_catalog_error(local_models, capsys):
    catalog = local_models.state.with_name("models.yaml")
    catalog.write_text(catalog.read_text() + "\nglimmer: missing_release\n")
    assert main(["pull", "glimmer"]) == 1
    assert "Model alias 'glimmer' points to unknown model 'missing_release'" in capsys.readouterr().err
    local_models.api.model_info.assert_not_called()


def test_variant_serving_overrides_inherit_release_defaults(local_models):
    import yaml

    catalog = local_models.state.with_name("models.yaml")
    releases = yaml.safe_load(catalog.read_text())
    model = releases["1.1-small"]
    model["serving"] = {
        "worker": "release_worker", "tokenizer": "release_tokenizer",
        "tool_parser": "atem", "reasoning_efforts": ["low"],
    }
    model["variants"]["solo"]["darwin-arm64"].update(
        model_id="solo-model", worker="solo_worker", tool_parser="none", reasoning_efforts=[],
    )
    catalog.write_text(yaml.safe_dump(releases))

    assert main(["pull", "1.1-small", "--variant", "solo"]) == 0
    selected = download.default_model()
    assert selected.model_id == "solo-model"
    assert selected.worker == "solo_worker"
    assert selected.tokenizer == "release_tokenizer"
    assert selected.tool_parser == "none"
    assert selected.reasoning_efforts == []
    assert "solo-model" in download.load_catalog().serving_ids()


@pytest.mark.parametrize("system,machine", [("Darwin", "arm64"), ("Linux", "x86_64")])
def test_glimmer_names_resolve_to_the_same_shipped_checkpoints(monkeypatch, system, machine):
    monkeypatch.setattr(download.platform, "system", lambda: system)
    monkeypatch.setattr(download.platform, "machine", lambda: machine)
    pinned = download._model_source("glimmer_1_0")
    assert download._model_source("1.0") == pinned
    catalog = model_catalog.load_catalog()
    current = download._model_source("glimmer")
    assert current == download._model_source(catalog.aliases["glimmer"])
    assert current.files and current.revision and current.tokenizer
    assert pinned.repo_id == "SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE"


def test_remove_selected_export_uses_its_declared_companions(local_models):
    cache = local_models
    extra, _ = cache.add("vision/extra.ptd", "extra")
    catalog = cache.state.with_name("models.yaml")
    catalog.write_text(catalog.read_text().replace("model.pte, pos_embed.bin]", "model.pte, pos_embed.bin, extra.ptd]"))
    assert main(["pull", "1.1-small", "--variant", "vision"]) == 0
    assert main(["pull", "--remove"]) == 0
    assert not extra.exists() and not cache.positions.exists() and not cache.vision.exists()
    assert cache.solo.exists()


@pytest.fixture
def ptn_catalog(tmp_path, monkeypatch):
    path = tmp_path / "ptn-models.yaml"
    path.write_text("""
local:
  backends:
    cuda:
      platform: linux-x86_64
      default_variant: glimmer-cuda
      variants:
        glimmer-cuda: {repo_id: owner/pte, revision: abc123, directory: glimmer-cuda}
        glimmer-native: {repo_id: owner/ptn, revision: abc123, directory: glimmer-native, files: [glimmer-native.ptn]}
    metal:
      platform: darwin-arm64
      default_variant: glimmer-native
      variants:
        glimmer-native: {repo_id: owner/ptn, revision: abc123, directory: glimmer-native, files: [glimmer-native.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    return path


@pytest.mark.parametrize("linux", [False, True])
def test_pull_then_serve_ptn_export_from_catalog_override(hub, ptn_catalog, monkeypatch, capsys, linux):
    if linux:
        monkeypatch.setattr(download.platform, "system", lambda: "Linux")
        monkeypatch.setattr(download.platform, "machine", lambda: "x86_64")
    filename = "glimmer-native/glimmer-native.ptn"
    files(hub, filename, "glimmer-cuda/glimmer-cuda.pte", "README.md")
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 0
    assert "Selected artifact: glimmer-native.ptn" in capsys.readouterr().out
    hub.api.model_info.assert_called_once_with("owner/ptn", revision="abc123", files_metadata=True)
    hub.fetch.assert_called_once_with("owner/ptn", filename, revision=hub.info.sha, force_download=False)
    model = hub.snapshot / filename
    assert download.default_model().path == model
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    assert serve.call_args.args[0] == model


def test_missing_catalog_override_is_reported(hub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(tmp_path / "missing.yaml"))
    assert main(["pull", "local"]) == 1
    assert "MUSE_INFERENCE_CATALOG names a missing file" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


@pytest.mark.parametrize(("failure", "status", "expected", "absent"), [
    (RevisionNotFoundError, 404, "export 'glimmer-native' is not available: owner/ptn has no revision abc123", "hf auth login"),
    (RepositoryNotFoundError, 401, "If owner/ptn is private or gated, log in with `hf auth login`", "has no revision"),
    (GatedRepoError, 403, "owner/ptn is gated: request access on its Hugging Face page", "has no revision"),
])
def test_hub_lookup_failures_keep_the_hub_reason(hub, ptn_catalog, capsys, failure, status, expected, absent):
    hub.state.parent.mkdir()
    hub.state.write_text("/previous/model.pte\n")
    hub.api.model_info.side_effect = failure(
        f"{status} Client Error: make sure you are authenticated",
        response=httpx.Response(status, request=httpx.Request("GET", "https://example.com/api/models/owner/ptn")),
    )
    assert main(["pull", "local", "--variant", "glimmer-native"]) == 1
    error = capsys.readouterr().err
    assert expected in error
    assert f"{status} Client Error: make sure you are authenticated" in error
    assert absent not in error
    hub.fetch.assert_not_called()
    assert hub.state.read_text() == "/previous/model.pte\n"


def test_remove_deletes_a_ptn_export(cached_export, capsys):
    model, blob = cached_export.add("native/model.ptn", "model")
    other, _ = cached_export.add("cuda/model.pte", "other")
    cached_export.state.write_text(download.PulledModel(path=model).model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.ptn" in capsys.readouterr().out
    assert not model.exists() and not model.is_symlink() and not blob.exists()
    assert other.read_bytes() == b"other"


@pytest.fixture
def dflash_catalog(tmp_path, monkeypatch):
    path = tmp_path / "dflash-models.yaml"
    path.write_text("""
local:
  backends:
    metal:
      platform: darwin-arm64
      default_variant: glimmer-dflash
      variants:
        glimmer-dflash: {repo_id: owner/ptn, revision: abc123, directory: glimmer-dflash, dflash: true, dflash_n_draft: 0, files: [glimmer.ptn, dflash.ptn]}
        glimmer-dflash2: {repo_id: owner/ptn, revision: abc123, directory: glimmer-dflash2, dflash: true, dflash_n_draft: 0}
        glimmer-solo: {repo_id: owner/ptn, revision: abc123, directory: glimmer-solo, files: [glimmer.ptn]}
        glimmer-plain: {repo_id: owner/ptn, revision: abc123, directory: glimmer-plain}
        glimmer-declared2: {repo_id: owner/ptn, revision: abc123, directory: glimmer-declared2, dflash: true, files: [glimmer.ptn, dflash2.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    return path


@pytest.mark.parametrize(("variant", "fetched"), [
    # A DFlash variant fetches the one draft serve uses, preferring DFlash over DFlash2.
    ("glimmer-dflash2", ["glimmer.ptn", "dflash.ptn"]),
    # A variant without DFlash fetches no draft.
    ("glimmer-plain", ["glimmer.ptn"]),
    # A declared list wins: drafts next to the export that it does not name are ignored.
    ("glimmer-solo", ["glimmer.ptn"]),
    ("glimmer-declared2", ["glimmer.ptn", "dflash2.ptn"]),
])
def test_pull_fetches_only_the_draft_serve_uses(hub, dflash_catalog, variant, fetched):
    files(hub, *(f"{variant}/{name}" for name in ("glimmer.ptn", "dflash.ptn", "dflash2.ptn")))
    assert main(["pull", "local", "--variant", variant]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [f"{variant}/{name}" for name in fetched]


def test_pull_fetches_the_dflash_draft_and_serves_with_it(hub, dflash_catalog, monkeypatch):
    files(hub, "glimmer-dflash/glimmer.ptn", "glimmer-dflash/dflash.ptn", "glimmer-solo/glimmer.ptn")
    assert main(["pull", "local"]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [
        "glimmer-dflash/glimmer.ptn",
        "glimmer-dflash/dflash.ptn",
    ]
    model = hub.snapshot / "glimmer-dflash/glimmer.ptn"
    selected = download.default_model()
    assert (selected.path, selected.dflash, selected.dflash_n_draft) == (model, True, 0)
    assert selected.files == ["glimmer.ptn", "dflash.ptn"]
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve"]) == 0
    served, settings = serve.call_args.args[:2]
    assert served == model and settings.dflash and settings.dflash_n_draft == 0
    options = glimmer.server_options(served, settings)
    assert options[options.index("--dflash-draft") + 1] == str(model.with_name("dflash.ptn"))


def test_discovered_variant_selects_the_model_and_fetches_its_draft(hub, dflash_catalog):
    files(hub, "glimmer-dflash2/glimmer.ptn", "glimmer-dflash2/dflash2.ptn", "glimmer-dflash2/README.md")
    assert main(["pull", "local", "--variant", "glimmer-dflash2"]) == 0
    assert [item.args[1] for item in hub.fetch.call_args_list] == [
        "glimmer-dflash2/glimmer.ptn",
        "glimmer-dflash2/dflash2.ptn",
    ]
    assert download.default_model().path == hub.snapshot / "glimmer-dflash2/glimmer.ptn"


def test_catalog_needs_a_model_besides_its_draft(hub, tmp_path, monkeypatch, capsys):
    path = tmp_path / "draft-only.yaml"
    path.write_text("""
local:
  default_variant: draft
  variants:
    draft:
      darwin-arm64: {repo_id: owner/ptn, revision: abc123, directory: d, files: [dflash.ptn]}
""")
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(path))
    assert main(["pull", "local"]) == 1
    assert "exactly one .pte or .ptn" in capsys.readouterr().err
    hub.api.model_info.assert_not_called()


def test_remove_deletes_the_draft_with_its_model(cached_export, capsys):
    model, blob = cached_export.add("native/model.ptn", "model")
    draft, draft_blob = cached_export.add("native/dflash.ptn", "draft")
    other, _ = cached_export.add("solo/model.ptn", "other")
    cached_export.state.write_text(download.PulledModel(path=model, dflash=True).model_dump_json())
    assert main(["pull", "--remove"]) == 0
    assert "Removed artifact: model.ptn" in capsys.readouterr().out
    for path in (model, blob, draft, draft_blob):
        assert not path.exists() and not path.is_symlink()
    assert other.read_bytes() == b"other"
