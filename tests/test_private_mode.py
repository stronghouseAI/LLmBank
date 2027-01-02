"""Private mode: nothing saved, nothing sent online, enforced by the server (ADR 0020)."""

import logging
from pathlib import Path

import pytest

from stronghouse.config import load_settings
from stronghouse.core.privacy import OFFLINE_REASON
from stronghouse.services.private_mode import HidePrivateRequests, PrivateMode
from stronghouse.services.skills import SkillError, SkillExecutor
from tests.test_api import client  # noqa: F401  (fixture)
from tests.test_cli import shai  # noqa: F401  (fixture)

SECRET = "my-secret-topic"


@pytest.fixture
def private_client(client):  # noqa: F811
    http, services = client
    assert http.put("/api/private", json={"on": True}).json()["on"] is True
    return http, services


def test_off_by_default_and_remembered_after_a_restart(tmp_path: Path):
    marker = tmp_path / "data" / "private-mode"
    mode = PrivateMode(marker)
    assert mode.on is False
    mode.set(True)
    assert PrivateMode(marker).on is True
    mode.set(False)
    assert PrivateMode(marker).on is False


def test_environment_setting_starts_private():
    assert load_settings({}).private is False
    assert load_settings({"STRONGHOUSE_PRIVATE": "off"}).private is False
    assert load_settings({"STRONGHOUSE_PRIVATE": ""}).private is False
    assert load_settings({"STRONGHOUSE_PRIVATE": "1"}).private is True


def test_failing_to_store_off_leaves_it_on(tmp_path: Path, monkeypatch):
    mode = PrivateMode(tmp_path / "private-mode", start_on=True)

    def refuse(*_args, **_kwargs):
        raise PermissionError

    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(PermissionError):
        mode.set(False)
    assert mode.on is True


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", f"/api/hub/search?q={SECRET}", None),
        ("GET", "/api/hub/files?repo_id=a/b", None),
        ("POST", "/api/downloads", {"repo_id": "a/b", "filename": "c.gguf"}),
        ("POST", "/api/jobs", {"prompt": SECRET}),
        ("POST", "/api/jobs/1/retry", None),
        ("POST", "/api/quests", {"task": SECRET, "agent_ids": [1]}),
    ],
)
def test_going_online_and_saving_work_are_refused(private_client, method, path, body):
    http, services = private_client
    response = http.request(method, path, json=body)
    assert response.status_code == 409
    assert "rivate mode" in response.json()["detail"]
    assert services.jobs.store.list() == []
    assert services.downloads.jobs() == []


def test_web_tool_is_refused_by_the_real_executor(private_client):
    http, _ = private_client
    body = {"name": "web_search", "arguments": {"query": SECRET}}
    answer = http.post("/api/chat/web", json=body).json()
    assert answer == {"result": f"Error: {OFFLINE_REASON}", "ok": False}


def test_running_agents_lose_web_skills_too():
    skills = SkillExecutor(lambda *_: None, is_offline=lambda: True)
    for name in ("web_search", "fetch_web_page", "read_news_feed"):
        with pytest.raises(SkillError, match="offline"):
            skills.execute(1, name, {"query": "x", "url": "https://example.org"})
    assert skills.execute(1, "calculator", {"expression": "2 + 2"})


def test_model_is_not_offered_web_tools(private_client):
    http, _ = private_client
    body = {"messages": [{"role": "user", "content": "hi"}], "web": True, "text_tool_calls": True}
    payload = http.post("/api/chat/preview", json=body).json()["payload"]
    assert "tools" not in payload
    assert payload["messages"] == body["messages"]


@pytest.mark.parametrize("private", [True, False])
def test_file_reads_are_logged_only_when_not_private(client, caplog, private):  # noqa: F811
    http, _ = client
    http.put("/api/private", json={"on": private})
    body = {"name": "read_file", "arguments": {"path": f"/nowhere/{SECRET}"}}
    with caplog.at_level(logging.INFO):
        assert http.post("/api/chat/files", json=body).json()["ok"] is False
    logged = " ".join(
        str(vars(record)) for record in caplog.records if "stronghouse" in record.name
    )
    assert (SECRET in logged) is not private


def test_access_log_lines_are_dropped_while_private(tmp_path: Path):
    mode = PrivateMode(tmp_path / "m")
    keep = HidePrivateRequests(mode).filter
    record = logging.makeLogRecord({"msg": "GET /api/library?search=x"})
    assert keep(record)
    mode.set(True)
    assert not keep(record)


def test_engine_status_carries_the_switch(private_client):
    http, _ = private_client
    assert http.get("/api/engine").json()["private"] is True
    http.put("/api/private", json={"on": False})
    assert http.get("/api/engine").json()["private"] is False


def test_terminal_switch(shai):  # noqa: F811
    run, services = shai
    assert "is off" in run("private")[1]
    code, output = run("private", "on")
    assert code == 0 and "Private mode is on" in output and "does not change your browser" in output
    assert services.private.on
    assert run("private", "off")[0] == 0
    assert not services.private.on


def test_terminal_chat_stays_offline(shai):  # noqa: F811
    run, services = shai
    run("load", "qwen3")
    run("private", "on")
    _, output = run("chat", "--web", answers=["/web on", "hello", "/exit"])
    assert "Private mode is on" in output and OFFLINE_REASON in output
    assert "tools" not in services.engine.chat_bodies[-1]
    code, output = run("ask", "--web", "hello")
    assert code == 1 and OFFLINE_REASON in output


def test_text_boxes_keep_typing_out_of_browser_services():
    import re
    from importlib import resources

    html = (resources.files("stronghouse.ui") / "static" / "index.html").read_text("utf-8")
    boxes = re.findall(r"<textarea[^>]*>", html)
    assert boxes
    for box in boxes:
        assert 'spellcheck="false"' in box and 'autocomplete="off"' in box
    assert 'translate="no"' in html
