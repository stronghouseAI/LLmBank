"""The phone remote: who gets in, what it passes on, and the terminal plumbing."""

import re
import stat
import sys
from importlib import resources
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stronghouse.api.remote_app import create_remote_app
from stronghouse.cli.client import ApiError
from stronghouse.config import load_settings
from stronghouse.core.remote_access import (
    LOCKOUT_SECONDS,
    MAX_FAILURES,
    LoginThrottle,
    same_origin,
)
from stronghouse.services.remote_token import load_or_create_token
from stronghouse.services.terminal import TerminalSession, ssh_command

TOKEN = "test-token"
ORIGIN = {"origin": "http://testserver"}
STATIC = Path(str(resources.files("stronghouse.ui") / "remote"))


class FakeApi:
    def __init__(self):
        self.posts = []

    def get(self, path, **_params):
        return {"/engine": {"state": "stopped"}, "/hardware": {}, "/library": []}[path]

    def post(self, path, body=None):
        self.posts.append((path, body))
        return {"ok": path}


@pytest.fixture
def api():
    return FakeApi()


@pytest.fixture
def client(tmp_path, api):
    settings = load_settings({"STRONGHOUSE_DATA_DIR": str(tmp_path)})
    echo = [sys.executable, "-c", "print('hello from', input())"]
    app = create_remote_app(
        settings,
        TOKEN,
        connector=lambda _start: api,
        terminal_factory=lambda: TerminalSession(echo),
    )
    return TestClient(app)


def sign_in(client, token=TOKEN):
    return client.post("/remote/api/login", json={"token": token}, headers=ORIGIN)


@pytest.mark.parametrize(
    "path", ["/remote/api/load", "/remote/api/unload", "/remote/api/bench", "/remote/api/wake"]
)
def test_actions_need_a_sign_in(client, api, path):
    assert client.post(path, json={"model_id": 1}, headers=ORIGIN).status_code == 401
    assert client.get("/remote/api/state").status_code == 401
    assert api.posts == []


def test_wrong_token_is_refused_and_repeats_lock_sign_in(client):
    for _ in range(MAX_FAILURES):
        assert sign_in(client, "nope").status_code == 401
    assert sign_in(client).status_code == 429


def test_cookie_is_hidden_from_scripts_and_other_sites(client):
    cookie = sign_in(client).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie


def test_another_website_cannot_drive_the_remote(client, api):
    sign_in(client)
    evil = {"origin": "https://evil.example"}
    assert client.post("/remote/api/unload", headers=evil).status_code == 403
    assert client.post("/remote/api/unload").status_code == 403
    assert api.posts == []
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/remote/terminal", headers=evil) as socket,
    ):
        socket.receive_bytes()


def test_load_passes_only_the_chosen_options_to_the_app(client, api):
    sign_in(client)
    body = {"model_id": 3, "context": 4096, "extra_args": "--evil"}
    assert client.post("/remote/api/load", json=body, headers=ORIGIN).status_code == 200
    assert api.posts == [
        ("/engine/start", {"context": 4096, "kv_cache_type": "f16", "model_id": 3})
    ]


def test_state_reports_an_app_that_is_not_running(tmp_path):
    def down(start):
        assert start is False, "looking at the phone must not start the app again"
        raise ApiError("not running")

    settings = load_settings({"STRONGHOUSE_DATA_DIR": str(tmp_path)})
    client = TestClient(create_remote_app(settings, TOKEN, connector=down))
    sign_in(client)
    assert client.get("/remote/api/state").json() == {
        "app_running": False,
        "detail": "not running",
    }


def test_terminal_carries_keys_in_and_output_back(client):
    sign_in(client)
    received = b""
    with client.websocket_connect("/remote/terminal", headers=ORIGIN) as socket:
        socket.send_json({"resize": [80, 24]})
        socket.send_json({"input": "the phone\r"})
        with pytest.raises(WebSocketDisconnect):
            while True:
                received += socket.receive_bytes()
    assert b"hello from the phone" in received


def test_terminal_needs_a_sign_in(client):
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/remote/terminal", headers=ORIGIN) as socket,
    ):
        socket.receive_bytes()


def test_lock_wears_off():
    throttle = LoginThrottle()
    for _ in range(MAX_FAILURES):
        throttle.record(False, now=100.0)
    assert throttle.is_locked(101.0)
    assert not throttle.is_locked(100.0 + LOCKOUT_SECONDS)


def test_same_origin_compares_host_and_port():
    assert same_origin("https://box.tail.ts.net", "box.tail.ts.net")
    assert not same_origin("http://box:1234", "box:8770")
    assert not same_origin(None, "box")


def test_token_is_kept_private_and_reused(tmp_path):
    path = tmp_path / "remote.token"
    first = load_or_create_token(path)
    assert load_or_create_token(path) == first
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_or_create_token(path, new=True) != first


def test_ssh_target_cannot_be_read_as_an_option():
    with pytest.raises(ValueError):
        load_settings({"STRONGHOUSE_REMOTE_SSH": "-oProxyCommand=x"})
    command = ssh_command("me@localhost", 22)
    assert command.index("--") < command.index("me@localhost")


def test_page_ids_exist_and_nothing_comes_from_the_internet():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    script = (STATIC / "remote.js").read_text(encoding="utf-8")
    used = set(re.findall(r'\$\("#([\w-]+)', script))
    assert used <= ids, f"missing from index.html: {sorted(used - ids)}"
    assert not re.search(r'(?:src|href)="(?:https?:)?//', html)
    for name in re.findall(r'(?:src|href)="([^"#]+)"', html):
        assert (STATIC / name).is_file(), name


def test_answer_is_only_for_the_signed_in(client, tmp_path):
    (tmp_path / "last-answer.md").write_text("an answer", encoding="utf-8")
    assert client.get("/remote/api/answer").status_code == 401
    sign_in(client)
    assert client.get("/remote/api/answer").json() == {"text": "an answer"}


def test_the_terminal_code_is_sent_compressed(client):
    response = client.get("/vendor/xterm.js", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-encoding"] == "gzip"
