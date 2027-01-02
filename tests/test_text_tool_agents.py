"""Agents on a model whose chat template has no tool support get their tools as text."""

import json
from pathlib import Path

import httpx
import pytest

from stronghouse.core.agents import Agent, tool_definitions
from stronghouse.services.engine import EngineController

PLAIN_TEMPLATE = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
TOOL_TEMPLATE = PLAIN_TEMPLATE + "{% if tools %}{{ tools }}{% endif %}"
TOOLS = tool_definitions(Agent("Sentinel", "", "", ["find_passages", "read_file"]))
CALL = {"name": "find_passages", "arguments": {"folder": "/mnt/shai/docs", "query": "guessing"}}


def engine_with(props: httpx.Response, reply: str, sent: list[dict]) -> EngineController:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return props
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    http = httpx.Client(transport=httpx.MockTransport(answer))
    engine = EngineController("llama-server", "127.0.0.1", 1, Path("unused.log"), http)
    engine._require_ready = lambda: None
    return engine


def opening() -> list[dict]:
    return [
        {"role": "system", "content": "You are Sentinel."},
        {"role": "user", "content": "How do I detect password guessing?"},
    ]


def test_a_model_without_tool_support_can_still_call_one():
    sent: list[dict] = []
    props = httpx.Response(200, json={"chat_template": PLAIN_TEMPLATE})
    reply = f"<tool_call>{json.dumps(CALL)}</tool_call>"
    turn = engine_with(props, reply, sent).complete_chat(opening(), TOOLS, 0.2)

    (call,) = turn.tool_calls
    assert (call.name, json.loads(call.arguments)) == (CALL["name"], CALL["arguments"])
    assert turn.content == ""
    assert "tools" not in sent[0]
    system = sent[0]["messages"][0]["content"]
    assert system.startswith("You are Sentinel.")
    assert "find_passages" in system and "read_file" in system


def test_earlier_calls_and_results_are_sent_as_text():
    sent: list[dict] = []
    props = httpx.Response(200, json={"chat_template": PLAIN_TEMPLATE})
    function = {"name": CALL["name"], "arguments": json.dumps(CALL["arguments"])}
    messages = [
        *opening(),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": function}]},
        {"role": "tool", "tool_call_id": "a", "content": "T1110.001 Password Guessing"},
    ]
    turn = engine_with(props, "See T1110.001.", sent).complete_chat(messages, TOOLS, 0.2)

    assert (turn.content, turn.tool_calls) == ("See T1110.001.", [])
    _, _, called, result = sent[0]["messages"]
    assert called["role"] == "assistant" and '"query": "guessing"' in called["content"]
    assert result["role"] == "user"
    assert "find_passages" in result["content"] and "T1110.001" in result["content"]
    assert messages[-1]["role"] == "tool"  # the agent's own record is untouched


@pytest.mark.parametrize(
    "props",
    [
        httpx.Response(200, json={"chat_template": TOOL_TEMPLATE}),
        httpx.Response(200, json={}),
        httpx.Response(404),
    ],
)
def test_other_models_keep_native_tools(props):
    sent: list[dict] = []
    engine_with(props, "Hello.", sent).complete_chat(opening(), TOOLS, 0.2)
    assert sent[0]["tools"] == TOOLS
    assert sent[0]["messages"] == opening()
