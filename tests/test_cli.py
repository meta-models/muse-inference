# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import platform
import re
import socket
from unittest.mock import Mock

import pytest
from muse_inference.cli import main
from muse_inference.config import load_settings


@pytest.mark.parametrize("launch", [None, "muse", "open-webui"])
def test_older_macos_fails_before_loading_model_or_launching_client(monkeypatch, capsys, launch):
    from muse_inference import runtime

    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: ("26.1", (), "arm64"))
    resolve = Mock(side_effect=AssertionError("must fail before model loading"))
    monkeypatch.setattr(runtime, "resolve_model", resolve)
    args = ["serve", "--model", "/missing/model.pte"]
    if launch:
        args += ["--launch", launch]
    assert main(args) == 1
    assert "Serving requires macOS 26.2 or newer; found 26.1" in capsys.readouterr().err
    resolve.assert_not_called()
    with pytest.raises(SystemExit) as result:
        main(["serve", "--help"])
    assert result.value.code == 0


@pytest.mark.parametrize("version", ["26.2", "26.2.1", "27.0"])
def test_supported_macos_matches_the_build_target(monkeypatch, version):
    import tomllib
    from pathlib import Path

    from muse_inference import runtime

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    target = project["tool"]["muse-inference"]["macos-deployment-target"]
    assert runtime.MINIMUM_MACOS == tuple(map(int, target.split(".")))
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: (version, (), "arm64"))
    runtime.check_platform()


def test_no_command_shows_quickstart_without_starting_a_server(monkeypatch, capsys):
    from muse_inference import runtime

    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main([]) == 0
    output = capsys.readouterr()
    assert "muse-inference pull glimmer\n" in output.out
    assert "muse-inference serve" in output.out
    assert not output.err
    serve.assert_not_called()


@pytest.mark.parametrize("contents", ["port = 0", "port = [", None])
def test_help_and_model_listing_survive_invalid_defaults(tmp_path, monkeypatch, capsys, contents):
    from muse_inference import config, download

    path = tmp_path / "default_config.toml"
    if contents is not None:
        path.write_text(contents)
    monkeypatch.setattr(config, "resource_path", lambda _: path)
    listed = Mock()
    monkeypatch.setattr(download, "list_models", listed)
    assert main([]) == 0
    for args in (["--help"], ["--version"], ["pull", "--help"], ["serve", "--help"]):
        with pytest.raises(SystemExit) as result:
            main(args)
        assert result.value.code == 0
    assert main(["pull", "--list"]) == 0
    listed.assert_called_once_with(None)
    assert not capsys.readouterr().err


@pytest.mark.parametrize("override", ["cli", "config"])
def test_valid_override_repairs_invalid_default_before_validation(tmp_path, monkeypatch, override):
    from muse_inference import config, runtime

    path = tmp_path / "default_config.toml"
    path.write_text(config.resource_path("default_config.toml").read_text().replace("port = 8000", "port = 0"))
    monkeypatch.setattr(config, "resource_path", lambda _: path)
    model = tmp_path / "model.pte"
    model.touch()
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    args = ["serve", "--model", str(model)]
    if override == "cli":
        args += ["--port", "8001"]
    else:
        overrides = tmp_path / "overrides.toml"
        overrides.write_text("port = 8001")
        args += ["--config", str(overrides)]
    assert main(args) == 0
    assert serve.call_args.args[1].port == 8001


def test_serve_exposes_session_capacity_flags(tmp_path, monkeypatch):
    from muse_inference import runtime

    model = tmp_path / "model.pte"
    model.touch()
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model)]) == 0
    assert serve.call_args.kwargs == {"evict_idle_sessions": False, "queue_requests": False}
    assert main(["serve", "--model", str(model), "--evict-idle-sessions", "--queue-requests"]) == 0
    assert serve.call_args.kwargs == {"evict_idle_sessions": True, "queue_requests": True}


def test_occupied_port_fails_before_loading_native_runtime(tmp_path, monkeypatch, capsys):
    from muse_inference import runtime

    model = tmp_path / "model.pte"
    model.touch()
    native = Mock(side_effect=AssertionError("must not load runtime"))
    monkeypatch.setattr(runtime, "native_dir", native)
    with socket.create_server(("127.0.0.1", 0)) as existing:
        port = existing.getsockname()[1]
        assert main(["serve", "--model", str(model), "--port", str(port)]) == 1
        error = capsys.readouterr().err
        assert f"Address already in use: 127.0.0.1:{port}" in error
        assert "--port " in error
        with socket.create_connection(existing.getsockname(), timeout=1):
            pass
    native.assert_not_called()


def test_localhost_reserves_both_loopbacks_and_releases_them_on_failure(tmp_path, monkeypatch):
    from muse_inference import runtime

    try:
        reservation = socket.create_server(("::1", 0), family=socket.AF_INET6)
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    with reservation:
        port = reservation.getsockname()[1]

    def inspect_listeners():
        for host in ("127.0.0.1", "::1"):
            with socket.create_connection((host, port), timeout=1):
                pass
        return tmp_path / "missing-runtime"

    monkeypatch.setattr(runtime, "native_dir", inspect_listeners)
    with pytest.raises(ValueError, match="Native runtime missing"):
        runtime.serve(tmp_path / "model.pte", load_settings({"host": "localhost", "port": port}))
    for host, family in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
        with socket.create_server((host, port), family=family):
            pass


def test_second_bind_failure_releases_first_listener(tmp_path, monkeypatch):
    from muse_inference import runtime

    try:
        occupied = socket.create_server(("::1", 0), family=socket.AF_INET6)
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    with occupied:
        port = occupied.getsockname()[1]
        addresses = socket.getaddrinfo("localhost", port, type=socket.SOCK_STREAM)
        monkeypatch.setattr(runtime.socket, "getaddrinfo", lambda *a, **kw: sorted(addresses))
        native = Mock(side_effect=AssertionError("must not load runtime"))
        monkeypatch.setattr(runtime, "native_dir", native)
        with pytest.raises(ValueError, match="Address already in use"):
            runtime.serve(tmp_path / "model.pte", load_settings({"host": "localhost", "port": port}))
        with socket.create_server(("127.0.0.1", port)):
            pass
        native.assert_not_called()


def test_startup_failure_releases_reserved_port(tmp_path, monkeypatch):
    from muse_inference import runtime

    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
    monkeypatch.setattr(runtime, "native_dir", lambda: tmp_path / "missing-runtime")
    with pytest.raises(ValueError, match="Native runtime missing"):
        runtime.serve(tmp_path / "model.pte", load_settings({"port": port}))
    with socket.create_server(("127.0.0.1", port)):
        pass


def test_config_file_requires_explicit_selection(tmp_path, monkeypatch):
    expected = load_settings({})

    (tmp_path / "config.toml").write_text("port=9000\n")
    monkeypatch.chdir(tmp_path)
    assert load_settings({}) == expected


@pytest.mark.parametrize(("system", "context", "dflash"), [("Darwin", 16384, True), ("Linux", 8192, False)])
def test_backend_tables_and_override_precedence(tmp_path, monkeypatch, system, context, dflash):
    monkeypatch.setattr(platform, "system", lambda: system)
    # Both backends turn DFlash on by default; a pulled model's mode overrides that.
    assert load_settings({}).dflash is True
    assert load_settings({}, model_defaults={"dflash": False}).dflash is False
    path = tmp_path / "config.toml"
    path.write_text(
        "context = 4096\nport = 8001\n"
        "[backends.metal]\ncontext = 16384\ndflash = true\n"
        "[backends.cuda]\ncontext = 8192\ndflash = false\n"
    )
    settings = load_settings({}, path, model_defaults={"dflash": not dflash})
    assert (settings.port, settings.context, settings.dflash) == (8001, context, dflash)
    assert load_settings({"context": 2048}, path).context == 2048


@pytest.mark.parametrize("bundled", [False, True])
def test_serve_tokenizer_flag_overrides_config_for_worker_and_formatter(tmp_path, monkeypatch, bundled):
    from muse_inference import runtime
    from muse_inference.resources import resource_path

    model = tmp_path / "rc.pte"
    model.touch()
    model.with_name("aoti_cuda_blob.ptd").touch()
    config = tmp_path / "rc.toml"
    config.write_text('tokenizer="tokenizers/glimmer_1_0"\n')
    external = tmp_path / "RC tokenizer"
    external.mkdir()
    (external / "tokenizer.json").touch()
    value = "tokenizers/glimmer_1_5" if bundled else str(external)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--config", str(config), "--model", str(model), "--tokenizer", value]) == 0
    options = runtime.server_options(*serve.call_args.args)
    assert options[options.index("--hf-tokenizer") + 1] == str(resource_path(value))
    assert options[options.index("--tokenizer-path") + 1] == str(resource_path(value) / "tokenizer.json")


def test_tokenizer_override_with_selected_model_starts_own_script_server(tmp_path, monkeypatch):
    from muse_inference import download, launch
    from muse_inference.resources import resource_path

    model = tmp_path / "selected.pte"
    model.touch()
    script = tmp_path / "run.py"
    script.touch()
    pulled = Mock(path=model, files=None)
    pulled.model_dump.return_value = {"tokenizer": "tokenizers/glimmer_1_0"}
    monkeypatch.setattr(download, "default_model", lambda: pulled)
    monkeypatch.setattr(launch, "reusable_server", Mock(side_effect=AssertionError("tokenizer cannot be verified")))
    start = Mock(return_value=0)
    monkeypatch.setattr(launch, "launch_script", start)
    assert main(["serve", "--tokenizer", "tokenizers/glimmer_1_5", str(script)]) == 0
    chosen, settings, *_ = start.call_args.args
    assert chosen == model and settings.tokenizer == str(resource_path("tokenizers/glimmer_1_5"))


@pytest.mark.parametrize(
    ("flags", "config"),
    [
        (["--kv-storage", "q4_gs32_zpf16"], None),
        (["--no-helion-attention"], None),
        (["--helion-attention"], None),
        (["--no-helion-kernels"], None),
        (["--helion-kernels"], None),
        (["--no-device-optimized-linears"], None),
        (["--native-device", "cpu"], None),
        (["--native-dflash-on-cpu"], None),
        (["--dflash-draft", "/missing/dflash2.ptn"], None),
        (["--native-dflash-stats"], None),
        (["--native-dflash-max-verify-rows", "24"], None),
        (["--native-cpu-threads", "16"], None),
        (["--native-kv-storage", "q4_1"], None),
        (["--native-vision-ptn", "/models/vision.ptn"], None),
        ([], 'kv_storage = "q4_gs32_zpf16"\n'),
        ([], "preserve_tool_names = true\n"),
        ([], "preserve_tool_names = false\n"),
        ([], "[backends.metal]\nhelion_attention = false\n[backends.cuda]\nhelion_kernels = false\n"),
    ],
)
def test_requested_serving_settings_start_own_script_server(tmp_path, monkeypatch, flags, config):
    # A running server cannot show its KV storage, Helion setting, native device or DFlash
    # draft, so a script asking for any of them must not reuse one that may run with another.
    from muse_inference import download, launch

    if any(flag.endswith("helion-attention") for flag in flags):
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    elif any(flag.endswith("helion-kernels") for flag in flags) or (config and "helion_kernels" in config):
        monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "selected.pte"
    model.touch()
    script = tmp_path / "run.py"
    script.touch()
    pulled = Mock(path=model, files=None)
    pulled.model_dump.return_value = {}
    monkeypatch.setattr(download, "default_model", lambda: pulled)
    monkeypatch.setattr(launch, "reusable_server", Mock(side_effect=AssertionError("cannot be verified")))
    start = Mock(return_value=0)
    monkeypatch.setattr(launch, "launch_script", start)
    if config is not None:
        path = tmp_path / "config.toml"
        path.write_text(config)
        flags = [*flags, "--config", str(path)]
    assert main(["serve", *flags, str(script)]) == 0
    assert start.call_args.args[0] == model


@pytest.mark.parametrize(("files", "draft", "vision"), [
    (["model.ptn", "dflash.ptn"], None, None),
    (["model.ptn", "dflash2.ptn"], "dflash2.ptn", None),
    (["model.ptn", "encoder.ptn"], None, "encoder.ptn"),
], ids=["draft beside", "named draft", "vision package"])
def test_a_selection_with_a_companion_starts_its_own_script_server(tmp_path, monkeypatch, files, draft, vision):
    # The selection's draft and vision package are not advertised either, so a script serving it starts its own server.
    from muse_inference import download, launch

    model = tmp_path / "model.ptn"
    for name in files:
        (tmp_path / name).touch()
    script = tmp_path / "run.py"
    script.touch()
    pulled = download.PulledModel(
        path=model, files=files, dflash=draft is not None or "dflash.ptn" in files, dflash_draft=draft,
        vision=vision,
    )
    monkeypatch.setattr(download, "default_model", lambda: pulled)
    monkeypatch.setattr(launch, "reusable_server", Mock(side_effect=AssertionError("cannot be verified")))
    start = Mock(return_value=0)
    monkeypatch.setattr(launch, "launch_script", start)
    assert main(["serve", str(script)]) == 0
    assert start.call_args.args[0] == model


def test_invalid_tokenizer_flag_explains_directory_requirement(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["serve", "--tokenizer", str(tmp_path)])
    assert error.value.code == 2
    assert "tokenizer folder containing tokenizer.json" in capsys.readouterr().err


def test_explicit_config_is_preserved_and_model_flag_overrides_it(tmp_path):
    path = tmp_path / "config.toml"
    original = '# My settings\nmodel="/models/saved"\nport=8080\n'
    path.write_text(original)
    settings = load_settings({"model": "/models/selected"}, path)
    assert settings.model == "/models/selected"
    assert settings.port == 8080
    assert settings.host == "127.0.0.1"
    assert path.read_text() == original


def test_missing_explicit_config_is_not_created(tmp_path):
    path = tmp_path / "missing.toml"
    with pytest.raises(ValueError, match="Configuration file does not exist"):
        load_settings({}, path)
    assert not path.exists()


def test_default_serve_reports_missing_model(capsys, tmp_path, monkeypatch):
    from muse_inference import download

    monkeypatch.setattr(download, "default_model_file", lambda: tmp_path / "default-model")
    assert main(["serve"]) == 1
    error = capsys.readouterr().err
    assert "muse-inference pull" in error and "--model" in error


@pytest.mark.parametrize("name", ["missing.pte", "model.json"])
def test_invalid_model_path_is_reported(tmp_path, name, capsys):
    (tmp_path / "model.json").write_text("{}")
    assert main(["serve", "--model", str(tmp_path / name)]) == 1
    assert "Expected an existing .pte or .ptn file" in capsys.readouterr().err


@pytest.mark.parametrize("contents", [[], ["nested/model.pte"], ["first.pte", "second.pte"]])
def test_directory_requires_exactly_one_immediate_pte(tmp_path, contents, capsys):
    for name in contents:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"model")
    assert main(["serve", "--model", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    if len(contents) == 2:
        assert "Pass the explicit file with --model" in error
        assert "first.pte" in error and "second.pte" in error
    else:
        assert "No .pte or .ptn file found directly" in error


def test_explicit_file_still_works_in_directory_with_multiple_models(tmp_path, monkeypatch):
    from muse_inference import runtime

    for name in ["first.pte", "second.pte"]:
        (tmp_path / name).write_bytes(b"model")
    selected = tmp_path / "second.pte"
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(selected)]) == 0
    assert serve.call_args.args[0] == selected
    assert serve.call_args.args[1].dflash is True


def test_no_dflash_overrides_enabled_config(tmp_path, monkeypatch):
    from muse_inference import runtime

    model = tmp_path / "model.pte"
    model.write_bytes(b"test model")
    config = tmp_path / "config.toml"
    config.write_text("dflash = true\n")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--config", str(config), "--no-dflash"]) == 0
    assert serve.call_args.args[1].dflash is False


@pytest.mark.parametrize(("config", "flags", "image"), [
    ("", [], True), ("", ["--image"], True), ("", ["--no-image"], False),
    ("image = false", [], False), ("image = false", ["--image"], True),
])
def test_serve_images_are_on_unless_turned_off(tmp_path, monkeypatch, capsys, config, flags, image):
    from muse_inference import runtime

    model = tmp_path / "model.pte"
    model.write_bytes(b"test model")
    path = tmp_path / "config.toml"
    path.write_text(config)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--config", str(path), "--model", str(model), *flags]) == 0
    assert serve.call_args.args[1].image is image
    # Asking for images from a text-only model says so and serves it.
    assert ("does not take images" in capsys.readouterr().err) is ("--image" in flags)


def test_asking_for_images_names_a_missing_position_table(tmp_path, monkeypatch, capsys, vision_pte):
    from muse_inference import runtime

    model = tmp_path / "model.pte"
    model.write_bytes(vision_pte)
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--image"]) == 1
    assert "pos_embed.bin next to model.pte" in capsys.readouterr().err
    serve.assert_not_called()


@pytest.mark.parametrize("setting", [
    "port = 0", "concurrency = -1", "unknown = 1", "backends = 1",
    "[backends.cdua]\ncontext = 4096", "[backends.cuda]\nunknown = 1",
    "[backends.native]\nunknown = 1", "[backends.native]\ndevice = \"tpu\"", "[backends.native]\nkv_cache = \"q8\"",
])
def test_invalid_configuration_is_rejected(tmp_path, setting):
    path = tmp_path / "config.toml"
    path.write_text(setting)
    with pytest.raises(ValueError):
        load_settings({}, path)


@pytest.mark.parametrize(("backend", "hint"), [
    ("rocm", "Run muse-inference pull glimmer or pass --model /path/to/model.ptn."),
    (None, "Run muse-inference pull glimmer or pass --model /path/to/model.pte."),
])
def test_serve_without_a_model_names_what_this_build_serves(monkeypatch, capsys, backend, hint):
    from muse_inference import download

    monkeypatch.setattr(download, "default_model", lambda: None)
    monkeypatch.setattr(download, "installed_backend", lambda: backend)
    assert main(["serve"]) == 1
    assert hint in capsys.readouterr().err


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
def test_ptn_settings_live_in_the_native_table_on_every_platform(tmp_path, monkeypatch, system):
    monkeypatch.setattr(platform, "system", lambda: system)
    defaults = load_settings({})
    assert (defaults.native_device, defaults.native_kv_storage, defaults.native_dflash) == ("auto", "fp16", True)
    path = tmp_path / "config.toml"
    path.write_text(
        "[backends.cuda]\ndflash = false\n"
        '[backends.native]\ndevice = "cpu"\nkv_cache = "q4_1"\ndflash = false\ndflash_draft = "/models/dflash2.ptn"\n'
    )
    settings = load_settings({}, path)
    assert (settings.native_device, settings.native_kv_storage, settings.native_dflash) == ("cpu", "q4_1", False)
    assert settings.dflash_draft == "/models/dflash2.ptn"
    path.write_text('[backends.native]\ndflash_draft = ""\n')
    assert load_settings({}, path).dflash_draft is None


@pytest.mark.parametrize(("setting", "message"), [
    ('native_device = "cpu"', "Set native_device as device in the [backends.native] table"),
    ('native_kv_storage = "q4_1"', "Set native_kv_storage as kv_cache in the [backends.native] table"),
    ('dflash_draft = "/models/dflash.ptn"', "Move dflash_draft into the [backends.native] table"),
    ('device = "cpu"', "device is a setting of .ptn models: put it in the [backends.native] table"),
    ('kv_cache = "q4_1"', "kv_cache is a setting of .ptn models: put it in the [backends.native] table"),
    ("[backends.cuda]\ndevice = \"cpu\"", "device is a setting of .ptn models"),
    ("[backends.native]\nnative_cpu_threads = 8", "pass --native-cpu-threads to serve"),
    ("[backends.native]\nnative_dflash_on_cpu = true", "pass --native-dflash-on-cpu to serve"),
    ("[backends.cuda]\nnative_device = \"cpu\"", "Set native_device as device"),
    ("native_dflash_on_cpu = true", "pass --native-dflash-on-cpu to serve"),
    ("native_cpu_threads = 8", "pass --native-cpu-threads to serve"),
    ("native_dflash_stats = true", "pass --native-dflash-stats to serve"),
    ("native_dflash_max_verify_rows = 24", "pass --native-dflash-max-verify-rows to serve"),
])
def test_ptn_settings_have_one_place_and_test_knobs_none_in_config(tmp_path, setting, message):
    path = tmp_path / "config.toml"
    path.write_text(setting)
    with pytest.raises(ValueError, match=re.escape(message)):
        load_settings({}, path)


@pytest.mark.parametrize(("table", "flags", "dflash", "note"), [
    # A copied default config keeps DFlash on, so a configured draft is served.
    ('dflash = true\ndflash_draft = "{draft}"', [], True, False),
    ('dflash_draft = "{draft}"', [], True, False),
    ('dflash = false\ndflash_draft = "{draft}"', [], False, True),
    ('dflash = false', ["--dflash-draft", "{draft}"], True, False),
    ('dflash = true', ["--no-dflash"], False, False),
])
def test_ptn_dflash_follows_the_native_table_not_the_platform_table(tmp_path, monkeypatch, capsys, table, flags,
                                                                    dflash, note):
    from muse_inference import runtime

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "models/glimmer.ptn"
    model.parent.mkdir()
    model.write_bytes(b"ptn")
    draft = tmp_path / "drafts/dflash2.ptn"
    draft.parent.mkdir()
    draft.write_bytes(b"draft")
    config = tmp_path / "config.toml"
    config.write_text("[backends.native]\n" + table.format(draft=draft) + "\n")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    args = [arg.format(draft=draft) for arg in flags]
    assert main(["serve", "--model", str(model), "--config", str(config), *args]) == 0
    assert serve.call_args.args[1].dflash is dflash
    assert ("A DFlash draft is set, but DFlash is off" in capsys.readouterr().err) is note


@pytest.mark.parametrize(("system", "flags", "pulled"), [("Darwin", [], False), ("Linux", ["--dflash"], False),
                                                       ("Linux", [], True)])
def test_the_native_table_draft_never_reaches_a_pte(tmp_path, monkeypatch, system, flags, pulled):
    from muse_inference import download, runtime

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    model = tmp_path / "model.pte"
    model.write_bytes(b"pte")
    (tmp_path / "aoti_cuda_blob.ptd").write_bytes(b"ptd")
    config = tmp_path / "config.toml"
    config.write_text(f'[backends.native]\ndflash_draft = "{tmp_path / "dflash2.ptn"}"\n')
    args = ["serve", "--config", str(config), *flags]
    if pulled:
        monkeypatch.setattr(download, "default_model", lambda: download.PulledModel(path=model, dflash=True))
    else:
        args += ["--model", str(model)]
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(args) == 0
    settings = serve.call_args.args[1]
    assert settings.dflash_draft is None and settings.dflash is True
    # The options a .pte is served with: its own DFlash program, no draft.
    from muse_inference import glimmer

    monkeypatch.setattr(glimmer, "installed_backend", lambda: None)
    assert "--dflash-draft" not in glimmer.server_options(model, settings)


@pytest.fixture
def serve_with_startup_error(tmp_path, monkeypatch):
    """Run the real server on a free port with an app whose startup raises `error`."""
    import sys
    import types
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from muse_inference import glimmer, runtime

    class WorkerError(RuntimeError):
        pass

    names = ("_vendor", "_vendor.llm_server", "_vendor.llm_server.hud", "_vendor.llm_server.hud.metrics", "_vendor.llm_server.worker_client")
    modules = {name: types.ModuleType(f"muse_inference.{name}") for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, module.__name__, module)
    modules["_vendor.llm_server.hud.metrics"].Metrics = Mock
    modules["_vendor.llm_server.worker_client"].WorkerError = WorkerError
    settings = load_settings({})
    (tmp_path / settings.worker).touch()
    monkeypatch.setattr(runtime, "native_dir", lambda: tmp_path)

    def serve(error):
        @asynccontextmanager
        async def lifespan(app):
            raise error
            yield

        app = FastAPI(lifespan=lifespan)
        app.state.telemetry = None
        monkeypatch.setattr(glimmer, "build_app", lambda *args, **kwargs: app)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            runtime.serve(tmp_path / "model.ptn", settings, listener)

    return serve, WorkerError


def test_worker_stopping_at_startup_is_reported_in_one_line(serve_with_startup_error, capsys):
    import logging

    serve, WorkerError = serve_with_startup_error
    with pytest.raises(ValueError, match=r"^worker exited during startup \(exit code 1\)$"):
        serve(WorkerError("worker exited during startup (exit code 1)"))
    error = capsys.readouterr().err
    assert "Traceback" not in error and "Application startup failed" not in error
    assert logging.getLogger("uvicorn.error").filters == []


def test_other_startup_errors_keep_the_server_traceback(serve_with_startup_error, capsys):
    serve, _ = serve_with_startup_error
    with pytest.raises(SystemExit):
        serve(RuntimeError("broken adapter"))
    error = capsys.readouterr().err
    assert "Traceback" in error and "broken adapter" in error and "Application startup failed" in error


def test_cli_exits_1_on_a_worker_startup_error(tmp_path, monkeypatch, capsys):
    from muse_inference import runtime

    model = tmp_path / "model.ptn"
    model.write_bytes(b"ptn")
    monkeypatch.setattr(runtime, "serve", Mock(side_effect=ValueError("worker exited during startup (exit code 1)")))
    assert main(["serve", "--model", str(model)]) == 1
    assert capsys.readouterr().err.endswith("muse-inference: worker exited during startup (exit code 1)\n")


@pytest.mark.parametrize("worker", [True, False])
def test_a_server_that_returns_after_a_failed_startup_still_fails(serve_with_startup_error, monkeypatch, worker):
    import asyncio
    import contextlib

    import uvicorn

    class ReturningServer:
        """uvicorn releases whose run() returns, instead of exiting, when startup fails."""

        def __init__(self, config):
            self.config, self.started = config, False

        def run(self, sockets=None):
            async def startup():
                pending = [{"type": "lifespan.startup"}]

                async def receive():
                    return pending.pop(0) if pending else {"type": "lifespan.shutdown"}

                async def send(message):
                    pass

                with contextlib.suppress(Exception):
                    await self.config.app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}}, receive, send)

            asyncio.run(startup())

    monkeypatch.setattr(uvicorn, "Server", ReturningServer)
    serve, WorkerError = serve_with_startup_error
    if worker:
        with pytest.raises(ValueError, match=r"^worker exited during startup \(exit code 1\)$"):
            serve(WorkerError("worker exited during startup (exit code 1)"))
    else:
        with pytest.raises(SystemExit) as stopped:
            serve(RuntimeError("broken adapter"))
        assert stopped.value.code == 3


def test_every_setting_is_compared_named_or_knowingly_reused_by_script_mode():
    from muse_inference.cli import UNADVERTISED_SETTINGS
    from muse_inference.config import Settings

    # A running server advertises its model ID, and scripts find it at its address.
    advertised, address = {"model_id"}, {"model", "host", "port"}
    # Script mode reuses a running server whatever these say; a new setting must join one of these sets.
    reused = {"worker", "tool_parser", "reasoning_efforts", "context", "concurrency", "prefix_cache_entries",
              "prefix_checkpoint_prompt_end", "dflash", "dflash_n_draft", "native_dflash"}
    assert set(Settings.model_fields) == advertised | address | UNADVERTISED_SETTINGS | reused
    assert not UNADVERTISED_SETTINGS & (advertised | address | reused)


def test_local_model_defaults_to_glimmer_1_5():
    settings = load_settings({"model": "local.pte"})
    assert settings.model_id == "glimmer_1_5"
    assert settings.tokenizer == "tokenizers/glimmer_1_5"
    assert settings.reasoning_efforts == ["low", "medium", "high", "xhigh"]


def test_the_1_0_tokenizer_keeps_low_medium_high():
    assert load_settings({"tokenizer": "tokenizers/glimmer_1_0"}).reasoning_efforts == ["low", "medium", "high"]


def test_configured_efforts_win_over_the_tokenizer_family(tmp_path):
    assert load_settings({"tokenizer": "tokenizers/glimmer_1_5", "reasoning_efforts": ["low"]}).reasoning_efforts == ["low"]
    config = tmp_path / "config.toml"
    config.write_text('tokenizer = "tokenizers/glimmer_1_5"\nreasoning_efforts = ["medium"]\n')
    assert load_settings({}, config).reasoning_efforts == ["medium"]
    assert load_settings({}, model_defaults={"tokenizer": "tokenizers/glimmer_1_5", "reasoning_efforts": []}).reasoning_efforts == []


def test_an_unknown_tokenizer_or_unreadable_catalog_keeps_the_defaults(tmp_path, monkeypatch):
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    assert load_settings({"tokenizer": str(folder)}).reasoning_efforts == ["low", "medium", "high"]
    monkeypatch.setenv("MUSE_INFERENCE_CATALOG", str(tmp_path / "missing.yaml"))
    assert load_settings({"tokenizer": "tokenizers/glimmer_1_5"}).reasoning_efforts == ["low", "medium", "high"]


def test_the_default_reply_limit_is_16384_and_can_be_turned_off():
    assert load_settings({}).default_max_tokens == 16384
    assert load_settings({"default_max_tokens": 0}).default_max_tokens == 0
    with pytest.raises(ValueError):
        load_settings({"default_max_tokens": -1})
