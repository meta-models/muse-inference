# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

import pytest
from muse_inference import glimmer, launch, webui
from muse_inference.cli import main
from muse_inference.config import load_settings


def wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    pytest.fail("Timed out waiting for subprocess")


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def run_launch(tmp_path):
    # Replace only model execution. Exercise the actual CLI, socket handoff,
    # HTTP readiness, environment, terminal signals and subprocess cleanup.
    (tmp_path / "sitecustomize.py").write_text("""
import json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import muse_inference.runtime

def serve(model, settings, listener=None, *, api_dialect="openai", evict_idle_sessions=False, queue_requests=False):
    root = Path(os.environ["LAUNCH_TEST_ROOT"])
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (root / "server.json").write_text(json.dumps({
        "pid": os.getpid(), "worker": worker.pid,
        "model": str(model), "settings": settings.model_dump(), "api_dialect": api_dialect,
        "evict_idle_sessions": evict_idle_sessions,
        "queue_requests": queue_requests,
    }))
    mode = os.environ["LAUNCH_TEST_MODE"]
    if mode == "startup-error":
        print("model could not be loaded", file=sys.stderr, flush=True)
        raise SystemExit(3)
    if mode == "timeout":
        time.sleep(60)
    time.sleep(0.15)
    print("Model HUD output", flush=True)
    if settings.native_dflash_stats:
        print("speculative stats: session 1 greedy proposed 14 accepted 9 verifies 2; totals proposed 14 accepted 9 verifies 2",
              file=sys.stderr, flush=True)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/crash":
                os._exit(3)
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            if mode == "crash" and os.environ["LAUNCH_CLIENT"] == "open-webui":
                threading.Timer(0.5, lambda: os._exit(3)).start()
        def log_message(self, *args): pass
    server = HTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False)
    server.socket.close()
    server.socket = listener
    server.serve_forever()

muse_inference.runtime.serve = serve

if os.environ.get("LAUNCH_CLIENT") == "open-webui":
    import muse_inference.webui, webbrowser
    root = Path(os.environ["LAUNCH_TEST_ROOT"])
    muse_inference.webui.WEBUI_PORT = int(os.environ["LAUNCH_WEBUI_PORT"])
    muse_inference.webui.STARTUP_TIMEOUT = 2
    muse_inference.webui.user_data_path = lambda *a, **kw: root / "data"
    webbrowser.open = lambda url: (root / "browser-url").write_text(url)
""")
    binary = tmp_path / "muse"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, signal, sys, time, urllib.request
from pathlib import Path
root = Path(os.environ["LAUNCH_TEST_ROOT"])
def interrupt(*args): (root / "interrupted").touch()
signal.signal(signal.SIGINT, interrupt)
client = os.environ["LAUNCH_CLIENT"]
if client == "opencode":
    config = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])
    url = config["providers"]["muse-inference"]["settings"]["baseURL"]
else:
    config = json.loads(os.environ[f"MUSE_INFERENCE_{client.upper()}_MODEL"]) if client in ("pi", "omp") else None
    url = sys.argv[sys.argv.index("--base-url") + 1] if client == "hermes" else config["baseUrl"] if config else os.environ["OPENROUTER_BASE_URL"]
with urllib.request.urlopen(url.removesuffix("/v1") + "/health", timeout=2) as response:
    assert response.status == 200
marker = root / f"{client}.json"
pending = marker.with_suffix(".tmp")
pending.write_text(json.dumps({
    "pid": os.getpid(), "args": sys.argv[1:], "cwd": os.getcwd(),
    "url": url, "key": os.environ["OPENROUTER_API_KEY"],
    "config": config,
    "skip_setup": os.environ.get("OMP_SKIP_SETUP"),
    "openai_key": os.environ.get("OPENAI_API_KEY"),
    "openai_url": os.environ.get("OPENAI_BASE_URL"),
}))
pending.replace(marker)
if os.environ["LAUNCH_TEST_MODE"] == "exit":
    raise SystemExit(7)
if os.environ["LAUNCH_TEST_MODE"] == "crash":
    # Crash the server after the client has recorded its PID, even on a busy host.
    try:
        urllib.request.urlopen(url.removesuffix("/v1") + "/crash", timeout=2)
    except OSError:
        pass
while not (root / "release").exists(): time.sleep(0.02)
"""
    )
    binary.chmod(0o755)
    (tmp_path / "pi").symlink_to(binary)
    (tmp_path / "omp").symlink_to(binary)
    (tmp_path / "hermes").symlink_to(binary)
    (tmp_path / "opencode").symlink_to(binary)
    webui = tmp_path / "open-webui"
    webui.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
root = Path(os.environ["LAUNCH_TEST_ROOT"])
(root / "webui.json").write_text(json.dumps({
    "pid": os.getpid(), "args": sys.argv[1:], "cwd": os.getcwd(),
    "env": {k: v for k, v in os.environ.items() if k in (
        "DATA_DIR", "DATABASE_URL", "ENABLE_PERSISTENT_CONFIG", "WEBUI_AUTH",
        "OPENAI_API_CONFIGS", "OPENAI_API_BASE_URLS", "DEFAULT_MODELS",
        "RAG_EMBEDDING_MODEL", "ENABLE_FOLLOW_UP_GENERATION", "DEFAULT_MODEL_METADATA",
        "PYTHONPATH", "WEBUI_SECRET_KEY",
    )},
}))
print("WebUI diagnostic output", flush=True)
if os.environ["LAUNCH_TEST_MODE"] == "webui-error": raise SystemExit(3)
if os.environ["LAUNCH_TEST_MODE"] == "webui-timeout": time.sleep(60)
Path(".webui_secret_key").touch(exist_ok=True)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/ready" else 404)
        self.end_headers()
        self.wfile.write(b'{"status":true}')
    def log_message(self, *args): pass
HTTPServer(("127.0.0.1", int(sys.argv[-1])), Handler).serve_forever()
"""
    )
    webui.chmod(0o755)
    model = tmp_path / "model.pte"
    model.touch()
    config = tmp_path / "config.toml"
    config.write_text("context=4096\nconcurrency=2\n")
    muse_config = tmp_path / "muse-config/muse/settings.json"
    muse_config.parent.mkdir(parents=True)
    muse_config.write_text('{"model":"my-usual-model"}')
    opencode_config = muse_config.parent.parent / "opencode/opencode.json"
    opencode_config.parent.mkdir()
    opencode_config.write_text('{"model":"my/usual-model"}')
    pi_config = tmp_path / "pi-agent"
    pi_config.mkdir()
    for name in ("settings.json", "models.json", "config.yml", "models.yml", "config.yaml", ".env"):
        (pi_config / name).write_text("{}")
    source = str(Path(launch.__file__).parents[1])

    @contextmanager
    def run(mode="exit", host="127.0.0.1", port=None, client="muse", webui_port=None, target_args=None):
        if port is None:
            with socket.create_server(("127.0.0.1", 0)) as listener:
                port = listener.getsockname()[1]
        if webui_port is None:
            with socket.create_server(("127.0.0.1", 0)) as listener:
                webui_port = listener.getsockname()[1]
        env = dict(
            os.environ,
            PATH=f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}",
            PYTHONPATH=os.pathsep.join([str(tmp_path), source]),
            PYTHONDONTWRITEBYTECODE="1",
            LAUNCH_TEST_ROOT=str(tmp_path),
            LAUNCH_TEST_MODE=mode,
            LAUNCH_CLIENT=client,
            LAUNCH_WEBUI_PORT=str(webui_port),
            WEBUI_SECRET_KEY="unrelated-key",
            XDG_CONFIG_HOME=str(muse_config.parent.parent),
            PI_CODING_AGENT_DIR=str(tmp_path / "pi-agent"),
            HERMES_HOME=str(tmp_path / "pi-agent"),
            OPENROUTER_API_KEY="existing-cloud-key",
            OPENROUTER_BASE_URL="https://example.invalid",
            OPENAI_API_KEY="existing-openai-key",
            OPENAI_BASE_URL="https://openai.example.invalid/v1",
        )
        # The fixture clients call a server on this machine. Keep outbound proxy settings intact.
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (
            env.get("no_proxy"), env.get("NO_PROXY"), "localhost,127.0.0.1,::1",
        )))
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"from muse_inference import launch; launch.STARTUP_TIMEOUT={2 if mode == 'timeout' else 8}; "
                "from muse_inference.cli import main; raise SystemExit(main())",
                "serve",
                "--model",
                str(model),
                "--config",
                str(config),
                "--host",
                host,
                "--port",
                str(port),
                *(target_args if target_args is not None else ["--launch", client]),
            ],
            cwd=tmp_path,
            env=env,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            yield proc, f"http://127.0.0.1:{port}/v1"
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
            assert muse_config.read_text() == '{"model":"my-usual-model"}'
            assert opencode_config.read_text() == '{"model":"my/usual-model"}'
            for name in ("settings.json", "models.json", "config.yml", "models.yml", "config.yaml", ".env"):
                assert (pi_config / name).read_text() == "{}"
            assert env["OPENROUTER_API_KEY"] == "existing-cloud-key"
            state = tmp_path / "server.json"
            if state.exists():
                server = json.loads(state.read_text())
                try:
                    wait_for(lambda: not alive(server["pid"]) and not alive(server["worker"]))
                finally:
                    # Do not leave a test worker running if cleanup regresses.
                    if alive(server["pid"]) or alive(server["worker"]):
                        os.killpg(server["pid"], signal.SIGKILL)
            state = tmp_path / f"{client}.json"
            if state.exists():
                assert not alive(json.loads(state.read_text())["pid"])
            state = tmp_path / "webui.json"
            if state.exists():
                assert not alive(json.loads(state.read_text())["pid"])

    return run


def test_script_runs_on_configured_endpoint_and_returns_its_exit_code(run_launch, tmp_path):
    script = tmp_path / "my prototype.py"
    script.write_text(
        "import sys, urllib.request\n"
        "from muse_inference import Client\n"
        "url = Client().base_url\n"
        "assert urllib.request.urlopen(url.removesuffix('/v1') + '/health').status == 200\n"
        "assert sys.argv[1:] == ['--port', 'two words']\n"
        "print(url)\n"
        "sys.exit(13)\n"
    )
    with run_launch(target_args=[script.name, "--", "--port", "two words"]) as (proc, url):
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 13, err
        assert out.strip() == url
        assert "Server ready. Launching" in err


@pytest.mark.parametrize("stats", [False, True], ids=["quiet", "dflash-stats"])
def test_script_mode_shows_the_dflash_stats_it_was_asked_for(run_launch, tmp_path, stats):
    script = tmp_path / "measure.py"
    script.write_text("print('done')\n")
    flags = ["--native-dflash-stats"] if stats else []
    with run_launch(target_args=[*flags, script.name]) as (proc, _):
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 0, err
        assert out.strip() == "done"
        assert ("totals proposed 14 accepted 9 verifies 2" in err) is stats
        # The rest of a successful server's log stays quiet.
        assert "Model HUD output" not in err


def test_positional_opencode_launch(run_launch):
    with run_launch(client="opencode", target_args=["opencode"]) as (proc, _):
        _, err = proc.communicate(timeout=10)
        assert proc.returncode == 7, err


@pytest.mark.parametrize("model_id,health,expected", [
    ("glimmer_1_5", 200, 17), ("muse-glimmer-30B", 200, 17), ("other", 200, 1), ("muse-glimmer-30B", 503, 1),
])
def test_attach_script_preserves_existing_service(tmp_path, model_id, health, expected):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"data": [{"id": model_id, "owned_by": "executorch"}]}
            self.send_response(health if self.path == "/health" else 200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            port = str(server.server_port)
            marker = tmp_path / "ran"
            script = tmp_path / "script.py"
            script.write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise SystemExit(17)\n"
            )
            args = ["serve", "--port", port, str(script)]
            assert main(args) == expected
            assert marker.exists() == (expected == 17)
            # A second invocation finds the same listener even after a script failure.
            assert main(args) == expected
            marker.unlink(missing_ok=True)
            path = tmp_path / "explicit.pte"
            assert main([*args, "--model", str(path)]) == 1
            path.touch()
            assert main([*args, "--model", str(path)]) == 1
            config = tmp_path / "config.toml"
            config.write_text(f'model = "{path}"\n')
            assert main([*args, "--config", str(config)]) == 1
            config.write_text('model_id = "different-checkpoint"\n')
            assert main([*args, "--config", str(config)]) == 1
            assert not marker.exists()
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
@pytest.mark.parametrize("client", ["muse", "pi", "omp", "hermes", "opencode"])
def test_launch_waits_for_server_and_preserves_exit_code(run_launch, tmp_path, host, client):
    with run_launch(host=host, client=client) as (proc, url):
        _, err = proc.communicate(timeout=10)
        assert proc.returncode == 7, err
        muse = json.loads((tmp_path / f"{client}.json").read_text())
        assert muse["url"] == url
        if client == "pi":
            extension = tmp_path / "pi-agent/extensions/muse-inference.js"
            assert extension.is_symlink()
            assert extension.resolve() == Path(launch.__file__).with_name("pi.mjs").resolve()
            assert muse["key"] == "existing-cloud-key"
            assert muse["config"] == {
                "baseUrl": url,
                "id": "glimmer_1_5",
                "contextWindow": 4096,
                "maxTokens": 1024,
                "reasoningEfforts": ["low", "medium", "high", "xhigh"],
                "input": ["text"],
            }
            assert muse["args"] == [
                "--extension",
                str(tmp_path / "pi-agent/extensions/muse-inference.js"),
                "--provider",
                "muse-inference",
                "--model",
                "glimmer_1_5",
            ]
        elif client == "omp":
            local_model = "muse-inference/glimmer_1_5"
            assert muse["key"] == "existing-cloud-key"
            assert muse["skip_setup"] == "1"
            assert muse["config"] == {
                "baseUrl": url,
                "id": "glimmer_1_5",
                "contextWindow": 4096,
                "maxTokens": 1024,
                "reasoningEfforts": ["low", "medium", "high", "xhigh"],
                "input": ["text"],
            }
            assert muse["args"] == [
                "--extension",
                str(Path(launch.__file__).with_name("omp.mjs").resolve()),
                "--model",
                local_model,
                "--smol",
                local_model,
                "--slow",
                local_model,
                "--plan",
                local_model,
                "--offline",
            ]
            assert not (tmp_path / "pi-agent/extensions").exists()
        elif client == "opencode":
            assert muse["args"] == ["--standalone"]
            assert muse["key"] == "existing-cloud-key"
            config = muse["config"]
            assert config["model"] == config["agents"]["title"]["model"] == "muse-inference/glimmer_1_5#low"
            assert config["plugins"] == [Path(launch.__file__).with_name("opencode").resolve().as_uri()]
            provider = config["providers"]["muse-inference"]
            assert provider["settings"] == {"baseURL": url, "apiKey": "muse-inference"}
            assert provider["package"] == "@opencode/ai/providers/openai-compatible"
            model = provider["models"]["glimmer_1_5"]
            assert model["limit"] == {"context": 4096, "output": 1024}
            assert model["capabilities"]["input"] == model["capabilities"]["output"] == ["text"]
            assert model["capabilities"]["reasoning"]["effort"] == ["low", "medium", "high", "xhigh"]
            assert model["compatibility"] == {"maxTokensField": "max_tokens", "supportsPromptCacheKey": False}
        elif client == "hermes":
            assert muse["key"] == "existing-cloud-key"
            assert muse["openai_key"] == "muse-inference"
            assert muse["openai_url"] == url
            assert muse["args"] == [
                "chat", "--cli", "--provider", "custom", "--model", "glimmer_1_5",
                "--base-url", url, "--api-key", "muse-inference", "--reasoning", "low",
            ]
        else:
            assert muse["key"] == "muse-inference"
            assert muse["args"] == [
                "--provider",
                "openrouter",
                "--model",
                "glimmer_1_5",
                "--base-url",
                url,
            ]
        assert Path(muse["cwd"]).samefile(tmp_path)
        server = json.loads((tmp_path / "server.json").read_text())
        assert server["model"] == str(tmp_path / "model.pte")
        assert server["settings"]["context"] == 4096
        assert server["settings"]["concurrency"] == 2
        assert server["api_dialect"] == ("openrouter" if client == "muse" else "openai")
        assert server["evict_idle_sessions"] is True
        assert server["queue_requests"] is (client in {"omp", "hermes", "opencode"})


@pytest.mark.parametrize(
    "mode,message",
    [
        ("startup-error", "model could not be loaded"),
        ("timeout", "Timed out waiting for the server"),
        ("crash", "Server exited while Muse was running"),
    ],
)
@pytest.mark.parametrize("client", ["muse", "pi", "omp", "hermes", "opencode"])
def test_server_failure_cleans_up_processes(run_launch, tmp_path, mode, message, client):
    with run_launch(mode=mode, client=client) as (proc, _):
        _, err = proc.communicate(timeout=10)
        assert proc.returncode == 1
        assert message.replace("Muse", {"muse": "Muse", "pi": "Pi", "omp": "Oh My Pi", "hermes": "Hermes Agent", "opencode": "OpenCode"}[client]) in err
        assert (tmp_path / f"{client}.json").exists() == (mode == "crash")


@pytest.mark.parametrize("client", ["muse", "pi", "omp", "hermes", "opencode"])
def test_occupied_port_does_not_launch_or_touch_existing_server(run_launch, tmp_path, client):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        with run_launch(port=listener.getsockname()[1], client=client) as (proc, _):
            _, err = proc.communicate(timeout=5)
            assert proc.returncode == 1
            assert "Address already in use" in err
            assert "--port " in err
            assert not (tmp_path / f"{client}.json").exists()
            assert not (tmp_path / "server.json").exists()
            assert listener.getsockname()[1] > 0


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("client", ["muse", "pi", "omp", "hermes", "opencode"])
def test_terminal_signals_and_cleanup(run_launch, tmp_path, sig, client):
    with run_launch(mode="wait", client=client) as (proc, _):
        wait_for(lambda: (tmp_path / f"{client}.json").exists())
        os.killpg(proc.pid, sig)
        if sig == signal.SIGINT:
            wait_for(lambda: (tmp_path / "interrupted").exists())
            assert proc.poll() is None
            server = json.loads((tmp_path / "server.json").read_text())
            assert alive(server["pid"]) and alive(server["worker"])
            (tmp_path / "release").touch()
        _, err = proc.communicate(timeout=10)
        assert proc.returncode == (0 if sig == signal.SIGINT else 143), err


@pytest.mark.parametrize(
    "client, message",
    [
        ("muse", "Muse is not installed"),
        ("pi", "npm install -g @earendil-works/pi-coding-agent"),
        ("omp", "Install from https://omp.sh"),
        ("hermes", "Install from https://hermes-agent.nousresearch.com"),
        ("opencode", "Install OpenCode 2 from https://opencode.ai"),
    ],
)
def test_missing_agent_fails_before_server_start(monkeypatch, client, message):
    monkeypatch.setattr(launch.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match=message):
        launch.launch_agent(Path("unused.pte"), load_settings({}), client)


@pytest.mark.parametrize("system,sidecar,images", [
    ("Darwin", False, False), ("Darwin", True, True), ("Linux", False, False), ("Linux", True, True),
])
@pytest.mark.parametrize("client", ["open-webui", "opencode", "pi", "omp"])
def test_launch_image_capabilities(tmp_path, monkeypatch, system, sidecar, images, client, vision_pte):
    model = tmp_path / "selected" / "model.pte"
    model.parent.mkdir()
    model.write_bytes(vision_pte)
    # A companion in the working directory must not enable a different export.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pos_embed.bin").touch()
    if sidecar:
        model.with_name("pos_embed.bin").touch()
    monkeypatch.setattr(platform, "system", lambda: system)

    monkeypatch.setenv("OMP_NO_WEBP", "0")
    monkeypatch.delenv("WEBUI_BANNERS", raising=False)
    monkeypatch.delenv("RAG_FILE_MAX_COUNT", raising=False)
    if client == "open-webui":
        env = webui._environment(tmp_path, "http://localhost:8000", "http://localhost:8080", model, "fixture")
        capabilities = json.loads(env["DEFAULT_MODEL_METADATA"])["capabilities"]
        assert capabilities["vision"] is images
        assert capabilities["file_upload"] is images
        if images:
            assert env["RAG_FILE_MAX_COUNT"] == "1"
            banner, = json.loads(env["WEBUI_BANNERS"])
            assert not banner["dismissible"]
            assert "one image per chat" in banner["content"].lower()
            assert "start a new chat" in banner["content"].lower()
        else:
            assert "WEBUI_BANNERS" not in env and "RAG_FILE_MAX_COUNT" not in env
        return

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    monkeypatch.setattr(launch.shutil, "which", lambda name: name)
    start = Mock(return_value=0)
    monkeypatch.setattr(launch, "_launch", start)
    launch.launch_agent(model, load_settings({"model_id": "fixture"}), client)
    env = start.call_args.args[-1]
    assert env["OMP_NO_WEBP"] == ("1" if client == "omp" and images else "0")
    assert os.environ["OMP_NO_WEBP"] == "0"
    if client == "opencode":
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        model_config = config["providers"]["muse-inference"]["models"]["fixture"]
        modalities = model_config["capabilities"]["input"]
        assert model_config["capabilities"]["output"] == ["text"]
    else:
        modalities = json.loads(env[f"MUSE_INFERENCE_{client.upper()}_MODEL"])["input"]
    assert modalities == (["text", "image"] if images else ["text"])


@pytest.mark.parametrize("client", ["pi", "omp", "hermes", "opencode"])
def test_agent_capabilities_follow_selected_model(tmp_path, monkeypatch, client):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    monkeypatch.setattr(launch.shutil, "which", lambda name: name)
    start = Mock(return_value=0)
    monkeypatch.setattr(launch, "_launch", start)
    settings = load_settings({"model_id": "fixture", "reasoning_efforts": [], "tool_parser": "none", "context": 1024})
    launch.launch_agent(tmp_path / "model.pte", settings, client)
    command, env = start.call_args.args[-2:]
    if client == "hermes":
        assert "--reasoning" not in command
    elif client == "opencode":
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        assert config["model"] == "muse-inference/fixture"
        model = config["providers"]["muse-inference"]["models"]["fixture"]
        assert not model["capabilities"]["reasoning"]["supported"]
        assert not model["capabilities"]["tools"]
        assert model["settings"] == {}
    else:
        model = json.loads(env[f"MUSE_INFERENCE_{client.upper()}_MODEL"])
        assert model["reasoningEfforts"] == []
        assert model["maxTokens"] == 256


def test_webui_preserves_caller_banners_and_deduplicates_its_notice(tmp_path, monkeypatch):
    def environment():
        return webui._environment(tmp_path, "http://localhost:8000", "http://localhost:8080", tmp_path / "model.pte", "fixture")

    first = {"id": "maintenance", "type": "warning", "content": "Maintenance tonight", "dismissible": True, "timestamp": 1}
    last = {**first, "id": "welcome", "content": "Welcome"}
    stale_notice = {**first, "id": "muse-inference-one-image"}
    raw = json.dumps([first, stale_notice, last, stale_notice])
    monkeypatch.setenv("WEBUI_BANNERS", raw)
    monkeypatch.setattr(webui, "supports_images", lambda _: False)
    assert environment()["WEBUI_BANNERS"] == raw
    monkeypatch.setattr(webui, "supports_images", lambda _: True)
    before, after, notice = json.loads(environment()["WEBUI_BANNERS"])
    assert [before, after] == [first, last]
    assert notice["id"] == "muse-inference-one-image" and "one image per chat" in notice["content"]
    assert os.environ["WEBUI_BANNERS"] == raw


@pytest.mark.parametrize("raw", ["broken JSON", "{}", '["not a banner"]'])
def test_invalid_webui_banner_list_is_not_silently_replaced(tmp_path, monkeypatch, raw):
    monkeypatch.setenv("WEBUI_BANNERS", raw)
    monkeypatch.setattr(webui, "supports_images", lambda _: True)
    with pytest.raises(ValueError, match="WEBUI_BANNERS must be a JSON list"):
        webui._environment(tmp_path, "http://localhost:8000", "http://localhost:8080", tmp_path / "model.pte", "fixture")


def test_pi_registration_updates_a_previous_installation(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    extension = tmp_path / "extensions/muse-inference.js"
    extension.parent.mkdir()
    extension.symlink_to(tmp_path / "removed-environment/muse_inference/pi.mjs")
    assert launch._register_pi_extension() == extension
    assert extension.resolve() == Path(launch.__file__).with_name("pi.mjs").resolve()
    assert launch._register_pi_extension() == extension


@pytest.mark.parametrize("symlink", [False, True])
def test_pi_registration_preserves_unrelated_extensions(tmp_path, monkeypatch, symlink):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    extension = tmp_path / "extensions/muse-inference.js"
    extension.parent.mkdir()
    original = tmp_path / "custom.js"
    original.write_text("// user extension")
    if symlink:
        extension.symlink_to(original)
    else:
        extension.write_text(original.read_text())
    with pytest.raises(ValueError, match="Pi (provider|extension)"):
        launch._register_pi_extension()
    assert extension.read_text() == "// user extension"
    assert extension.is_symlink() == symlink


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_webui_launch_and_shutdown_preserves_hud(run_launch, tmp_path, sig):
    with run_launch(mode="wait", client="open-webui") as (proc, url):
        wait_for(lambda: (tmp_path / "browser-url").exists())
        webui = json.loads((tmp_path / "webui.json").read_text())
        env = webui["env"]
        assert env["OPENAI_API_BASE_URLS"] == url
        assert env["WEBUI_AUTH"] == env["ENABLE_PERSISTENT_CONFIG"] == "false"
        assert env["RAG_EMBEDDING_MODEL"] == ""
        assert env["ENABLE_FOLLOW_UP_GENERATION"] == "false"
        assert env["DEFAULT_MODELS"] == "glimmer_1_5"
        assert "PYTHONPATH" not in env and "WEBUI_SECRET_KEY" not in env
        assert json.loads(env["OPENAI_API_CONFIGS"])["0"]["headers"] == {
            "x-session-affinity": "{{CHAT_ID}}"
        }
        assert json.loads(env["DEFAULT_MODEL_METADATA"])["capabilities"]["builtin_tools"] is False
        data = tmp_path / "data/open-webui"
        assert Path(webui["cwd"]) == data
        assert Path(env["DATA_DIR"]) == data
        assert (data / ".webui_secret_key").exists()
        assert webui["args"][:4] == ["serve", "--host", "127.0.0.1", "--port"]
        assert (tmp_path / "browser-url").read_text() == f"http://127.0.0.1:{webui['args'][-1]}"
        server = json.loads((tmp_path / "server.json").read_text())
        assert server["evict_idle_sessions"] is True
        assert server["api_dialect"] == "openai"
        os.killpg(proc.pid, sig)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == (130 if sig == signal.SIGINT else 143), err
        assert "Model HUD output" in out
        assert "WebUI diagnostic output" not in out + err
        assert "WebUI diagnostic output" in (data / "webui.log").read_text()


@pytest.mark.parametrize(
    "mode, message",
    [
        ("startup-error", "Model server exited before it was ready"),
        ("webui-error", "Open WebUI exited before it was ready"),
        ("webui-timeout", "Timed out waiting for Open WebUI"),
        ("crash", "Model server exited"),
    ],
)
def test_webui_failures_clean_up_owned_children(run_launch, tmp_path, mode, message):
    with run_launch(mode=mode, client="open-webui") as (proc, _):
        _, err = proc.communicate(timeout=15)
        assert proc.returncode == 1
        assert message in err
        assert "webui.log" in err
        assert not (tmp_path / "browser-url").exists() or mode == "crash"


def test_webui_occupied_port_does_not_start_model(run_launch, tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        with run_launch(client="open-webui", webui_port=listener.getsockname()[1]) as (proc, _):
            _, err = proc.communicate(timeout=5)
            assert proc.returncode == 1
            assert "Address already in use" in err
            assert "Stop the service using this port" in err
            assert "Or choose another port" not in err
            assert not (tmp_path / "server.json").exists()
            assert listener.getsockname()[1] > 0


def test_missing_webui_has_install_instructions(monkeypatch):
    monkeypatch.setattr(webui.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="uv tool install --python 3.12 open-webui==0.13.3"):
        webui.launch_open_webui(Path("unused.pte"), load_settings({}))


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
def test_no_image_serves_a_vision_pte_as_text_only(tmp_path, monkeypatch, vision_pte, system):
    monkeypatch.setattr(glimmer.platform, "system", lambda: system)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: "--image, --no-image")
    model = tmp_path / "model.pte"
    model.write_bytes(vision_pte)
    table = tmp_path / "pos_embed.bin"
    table.touch()
    (tmp_path / "aoti_cuda_blob.ptd").touch()
    on, off = load_settings({}), load_settings({"image": False})
    options = glimmer.server_options(model, on)
    assert options[options.index("--pos-embed-path") + 1] == str(table)
    assert "--no-image" not in options and glimmer.accepts_images(model, on)
    for present in (True, False):
        # The encoder stays off with or without the position table that images need.
        if not present:
            table.unlink()
        options = glimmer.server_options(model, off)
        assert "--no-image" in options and "--pos-embed-path" not in options
        assert not glimmer.accepts_images(model, off)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: "")
    with pytest.raises(ValueError, match="no --no-image"):
        glimmer.server_options(model, off)


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
@pytest.mark.parametrize("image", [True, False])
def test_a_text_only_pte_serves_the_same_with_images_on_or_off(tmp_path, monkeypatch, text_pte, system, image):
    monkeypatch.setattr(glimmer.platform, "system", lambda: system)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: "")
    model = tmp_path / "model.pte"
    model.write_bytes(text_pte)
    (tmp_path / "aoti_cuda_blob.ptd").touch()
    options = glimmer.server_options(model, load_settings({"image": image}))
    assert not {"--image", "--no-image", "--pos-embed-path"} & set(options)
    assert not glimmer.accepts_images(model, load_settings({"image": image}))


def test_no_image_leaves_out_a_ptn_vision_package(tmp_path):
    model = tmp_path / "model.ptn"
    settings = load_settings({"native_vision_ptn": "/models/vision.ptn", "image": False})
    assert glimmer.native_vision_options(settings) == []
    assert not glimmer.accepts_images(model, settings)


@pytest.mark.parametrize(("vision", "images"), [(True, True), (False, False)])
def test_open_webui_offers_images_for_a_ptn_with_a_vision_package(tmp_path, vision, images):
    # The agent launchers and Open WebUI decide image support the same way.
    settings = load_settings({"native_vision_ptn": "/models/vision.ptn"} if vision else {})
    model = tmp_path / "model.ptn"
    model.touch()
    assert glimmer.accepts_images(model, settings) is images
    env = webui._environment(
        tmp_path, "http://localhost:8000", "http://localhost:8080", model, "fixture", images=glimmer.accepts_images(model, settings)
    )
    capabilities = json.loads(env["DEFAULT_MODEL_METADATA"])["capabilities"]
    assert capabilities["vision"] is images and capabilities["file_upload"] is images
