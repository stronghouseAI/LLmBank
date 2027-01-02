"""A reply stuck on the same block is stopped; ordinary repetition is not."""

import json

import pytest

from stronghouse.api.loop_guard import stop_loops
from stronghouse.core.repetition import RepetitionWatch, surplus_copies
from tests.test_cli import shai  # noqa: F401 - fixture

BLOCK = (
    "\n---\n\n`tcp` opens a raw socket and shows packets 🔍 as they flow by.\n\n"
    + "".join(f"*   `tcp` -x{n}` (example number {n})\n" for n in range(12))
    + "\nSummary: it is widely used for network troubleshooting.\n"
)
# The busiest parts of a good answer to the same question: near-identical rows and commands.
GOOD_ANSWER = (
    "## Common Use Cases\n\n| Scenario | Command |\n|----------|---------|\n"
    + "".join(
        f"| **{use}** | `sudo tcpdump -i eth0 {rule}` |\n"
        for use, rule in [
            ("Quick packet dump", "-c 5"),
            ("Monitor HTTP traffic", "tcp port 80"),
            ("Debug a ping problem", "icmp"),
            ("Check firewall rules", "'not port 22'"),
            ("Inspect DNS traffic", "port 53"),
            ("Capture TLS handshake", "port 443"),
        ]
    )
    + "".join(
        f"\n---\n\n### {n}. Increase verbosity\n\n```\n# Level {n}\ntcpdump -{'v' * n}\n```\n"
        for n in range(1, 30)
    )
    + "\n```\n# Show all interfaces\ntcpdump -D\n\n# Capture on eth0\ntcpdump -i eth0\n```\n" * 3
)
INTRO = "`tcpdump` is a packet analyzer.\n"


def _watch(text: str, size: int = 7) -> tuple[int | None, int]:
    """Stream `text` in small pieces: the surplus found, and how much had arrived."""
    watch = RepetitionWatch()
    for start in range(0, len(text), size):
        surplus = watch.add(text[start : start + size])
        if surplus is not None:
            return surplus, start + size
    return None, len(text)


def test_a_stuck_reply_is_stopped_early_and_keeps_one_copy():
    text = INTRO + BLOCK * 19
    surplus, arrived = _watch(text)
    assert surplus is not None and arrived < len(INTRO + BLOCK * 6)
    assert text[: arrived - surplus].rstrip() == (INTRO + BLOCK).rstrip()


def test_one_word_over_and_over_is_stopped():
    surplus, _ = _watch("Well, " + "the " * 3000)
    assert surplus is not None


@pytest.mark.parametrize(
    "text",
    [
        "| Port | Use |\n|---|---|\n" + "|      |     |\n" * 200,
        "data = [" + "0, " * 1000 + "]",
        "".join(f"    assert add({n}, 1) == {n + 1}\n" for n in range(400)),
        "".join(f"- [ ] Check server {n}: disk, memory, network\n" for n in range(300)),
        "<div class='card'><p>Text</p></div>\n" * 60,
        "-" * 3000,
        INTRO + BLOCK * 3,
        GOOD_ANSWER,
    ],
    ids=[
        "empty table",
        "zeros",
        "tests",
        "checklist",
        "html",
        "rule",
        "three copies",
        "good answer",
    ],
)
def test_ordinary_repetition_is_left_alone(text):
    assert _watch(text)[0] is None


def test_short_text_is_fine():
    assert surplus_copies("") is None and surplus_copies("hi") is None


def _event(**delta: str) -> bytes:
    body = {"choices": [{"delta": delta}]}
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n".encode()


def test_the_stream_is_unchanged_when_nothing_loops():
    chunks = [_event(reasoning_content="Hm"), _event(content="Fine 🔍"), b"data: [DONE]\n\n"]
    assert list(stop_loops(iter(chunks))) == chunks


@pytest.mark.parametrize("field", ["content", "reasoning_content"])
def test_the_stream_ends_with_a_loop_event_even_when_chunks_split_events(field):
    raw = b"".join(_event(**{field: BLOCK}) for _ in range(50))
    sent = list(stop_loops(raw[i : i + 100] for i in range(0, len(raw), 100)))
    loop = json.loads(sent[-1].decode().strip().removeprefix("data: "))["loop"]
    assert loop["field"] == field and loop["drop"] > 0
    assert len(b"".join(sent)) < len(raw) / 2


def test_the_next_question_does_not_resend_the_copies(shai):  # noqa: F811
    run, services = shai
    run("load", "qwen3")
    services.engine.replies = [[{"content": INTRO}] + [{"content": BLOCK}] * 19]
    code, out = run("chat", answers=["explain tcpdump", "and?", "/exit"])
    assert code == 0 and "stuck repeating itself" in out
    kept = services.engine.chat_bodies[-1]["messages"][1]["content"]
    assert kept == (INTRO + BLOCK).rstrip()
