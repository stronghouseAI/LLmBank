"""Reading long files in parts, finding passages in books, and whole-book summaries."""

import json
from pathlib import Path

import httpx
import pytest

from stronghouse.core.agents import QuestState
from stronghouse.core.book_summary import SECTION_CHARS, group_notes
from stronghouse.core.passages import heading_before, query_terms
from stronghouse.core.text_parts import part_at, part_starts, split_text
from stronghouse.services.engine import ContextFullError, EngineController, EngineError
from stronghouse.services.quest_runner import FORGOTTEN_RESULT, QuestRunner
from stronghouse.services.skills import SkillError, SkillExecutor
from stronghouse.services.skills.files import READ_PART_CHARS
from stronghouse.storage.agent_store import AgentStore
from tests.test_agents import ScriptedModel, make_agent, say, use, wait_for_state

FILLER = "The quick brown fox jumps over the lazy dog near the river bank today.\n"


def book(*chapters: tuple[str, str], padding: int = 100) -> str:
    """A long Markdown text with the given (heading, sentence) chapters far apart."""
    return "".join(
        f"## {heading}\n{FILLER * padding}{text}\n{FILLER * padding}" for heading, text in chapters
    )


@pytest.fixture
def skills() -> SkillExecutor:
    return SkillExecutor(lambda *_: None)


@pytest.fixture
def library(tmp_path: Path) -> Path:
    folder = tmp_path / "ingest"
    (folder / "_set-aside").mkdir(parents=True)
    crypto = book(
        ("Randomness", "Entropy is gathered by the kernel."),
        ("Nonces", "Reusing a nonce with AES-GCM reveals the authentication key."),
    )
    (folder / "Serious Cryptography, A Practical Introduction #1 & More.md").write_text(crypto)
    (folder / "A Beginner\u2019s Guide.md").write_text(book(("Lists", "A list holds values.")))
    (folder / "_set-aside" / "Old.md").write_text(book(("Ciphers", "The nonce must be unique.")))
    (folder / "scan.pdf").write_bytes(b"%PDF-1.4 nonce")
    return folder


# ----- parts -----


@pytest.mark.parametrize("text", ["", "short", FILLER * 500, "x" * 20_001, "é \u2019" * 9000])
def test_parts_join_back_into_the_same_text(text: str):
    parts = split_text(text, 6000)
    assert "".join(parts) == text
    assert all(len(part) <= 6000 for part in parts)


def test_part_at_agrees_with_the_part_boundaries():
    starts = part_starts(FILLER * 500, 6000)
    assert part_at(starts, 0) == 1
    assert part_at(starts, starts[2]) == 3 and part_at(starts, starts[2] - 1) == 2


def test_every_part_of_a_long_file_can_be_read(skills: SkillExecutor, tmp_path: Path):
    path = tmp_path / "book.md"
    text = FILLER * 1000 + "THE LAST LINE"
    path.write_text(text)
    count = len(part_starts(text, READ_PART_CHARS))
    read = []
    for number in range(1, count + 1):
        result = skills.execute(1, "read_file", {"path": str(path), "part": number})
        header, body = result.split("\n", 1)
        assert f"Part {number} of {count}" in header
        read.append(body)
    assert "".join(read) == text
    first = skills.execute(1, "read_file", {"path": str(path)})
    assert "Use part=2 to read on" in first


@pytest.mark.parametrize("part", ["0", "9999", "two"])
def test_wrong_part_numbers_are_explained(skills: SkillExecutor, tmp_path: Path, part: str):
    path = tmp_path / "book.md"
    path.write_text(FILLER * 1000)
    with pytest.raises(SkillError, match="part"):
        skills.execute(1, "read_file", {"path": str(path), "part": part})


def test_plain_quotes_find_curly_file_names_and_typos_get_a_hint(skills, library: Path):
    text = skills.execute(1, "read_file", {"path": str(library / "A Beginner's Guide.md")})
    assert "Part 1 of" in text
    with pytest.raises(SkillError, match="Did you mean: A Beginner\u2019s Guide"):
        skills.execute(1, "read_file", {"path": str(library / "Beginner Guide.md")})


def test_search_files_reads_books_over_two_megabytes(skills, tmp_path: Path):
    path = tmp_path / "big.md"
    path.write_text(FILLER * 40_000 + "zanzibar")
    assert path.stat().st_size > 2 * 1024 * 1024
    assert str(path) in skills.execute(
        1, "search_files", {"folder": str(tmp_path), "query": "Zanzibar"}
    )


# ----- passages -----


def test_query_terms_drop_filler_words_and_endings():
    assert query_terms("What do my books say about encrypting files?") == ["encrypt", "file"]
    assert query_terms("Is C++ or C# running?") == ["c++", "c#", "run"]
    assert query_terms("what is this about?") == []


def test_headings_inside_code_blocks_are_not_chapters():
    text = "# Real\n```\n# install it\n```\nbody"
    assert heading_before(text, len(text)) == "Real"


def test_passages_name_the_book_part_and_section(skills, library: Path):
    result = skills.execute(
        1, "find_passages", {"folder": str(library), "query": "Why is reusing a nonce dangerous?"}
    )
    first = result.split("[1]")[1].split("[2]")[0]
    assert "Serious Cryptography, A Practical Introduction #1 & More" in first
    assert "Reusing a nonce with AES-GCM" in first
    assert 'Section: "Nonces"' in first
    assert "Old, part" in result  # subfolders are searched too
    assert "Searched 3 text files. Skipped 1 PDFs" in result


def test_the_cited_part_really_holds_the_passage(skills, library: Path):
    path = library / "Serious Cryptography, A Practical Introduction #1 & More.md"
    result = skills.execute(1, "find_passages", {"folder": str(path), "query": "AES-GCM nonce"})
    part = result.split("part ")[1].split(" of")[0]
    assert "AES-GCM" in skills.execute(1, "read_file", {"path": str(path), "part": part})


def test_explanations_rank_above_index_pages(skills, tmp_path: Path):
    index = "".join(f"nonce, {n}, {n + 9}, {n + 40}-{n + 45}\n" for n in range(100, 140))
    text = book(("Randomness", "A nonce is a number used once.")) + " " * 800 + index
    (tmp_path / "a.md").write_text(text)
    result = skills.execute(1, "find_passages", {"folder": str(tmp_path), "query": "nonce"})
    assert "number used once" in result.split("[2]")[0]


def test_one_book_cannot_fill_the_results(skills, tmp_path: Path):
    (tmp_path / "loud.md").write_text(("nonce " * 20 + FILLER * 12) * 20)
    (tmp_path / "quiet.md").write_text(FILLER * 50 + "One nonce here.\n" + FILLER * 50)
    result = skills.execute(1, "find_passages", {"folder": str(tmp_path), "query": "nonce"})
    assert result.count("loud, part") == 2 and "quiet, part" in result


def test_no_match_and_empty_questions_are_explained(skills, library: Path):
    arguments = {"folder": str(library), "query": "xylophone"}
    assert "No passages match" in skills.execute(1, "find_passages", arguments)
    with pytest.raises(SkillError, match="key words"):
        skills.execute(1, "find_passages", {"folder": str(library), "query": "what is it?"})
    with pytest.raises(SkillError, match="does not exist"):
        skills.execute(1, "find_passages", {"folder": "/nowhere/at/all", "query": "nonce"})


# ----- summaries -----


class FakeWriter:
    """Answers every prompt, refusing ones over `limit` characters like a full context."""

    def __init__(self, limit: int = 100_000, answer: str = "Notes."):
        self.limit, self.answer = limit, answer
        self.prompts: list[str] = []

    def __call__(self, prompt: str, max_tokens: int) -> str:
        if len(prompt) > self.limit:
            raise ContextFullError("too long")
        self.prompts.append(prompt)
        return self.answer


def test_summary_reads_the_whole_book_including_the_end(tmp_path: Path):
    path = tmp_path / "book.md"
    text = "\n".join(f"line {number} of the book" for number in range(5000))
    path.write_text(text)
    writer = FakeWriter()
    skills = SkillExecutor(lambda *_: None, write_text=writer)
    seen: list[tuple[int, int]] = []
    result = skills.execute(
        1, "summarize_file", {"path": str(path)}, on_progress=lambda *p: seen.append(p)
    )
    total = len(split_text(text, SECTION_CHARS))
    everything = "\n".join(writer.prompts)
    assert all(f"line {number} of the book" in everything for number in range(5000))
    assert f"All {total} sections were read." in result
    assert seen[0] == (0, total) and seen[-1] == (total, total)


def test_long_notes_are_merged_until_they_fit(tmp_path: Path):
    path = tmp_path / "book.md"
    path.write_text(FILLER * 5000)
    writer = FakeWriter(answer="n" * 2500)
    SkillExecutor(lambda *_: None, write_text=writer).execute(
        1, "summarize_file", {"path": str(path)}
    )
    assert max(len(prompt) for prompt in writer.prompts) < SECTION_CHARS + 1000
    assert "covering all of" in writer.prompts[-1]


def test_group_notes_always_shrinks_the_list():
    assert len(group_notes(["n" * 50_000] * 30)) == 10


def test_sections_are_halved_for_a_small_context(tmp_path: Path):
    path = tmp_path / "book.md"
    path.write_text(FILLER * 300 + "FINAL WORD")
    writer = FakeWriter(limit=4000)
    skills = SkillExecutor(lambda *_: None, write_text=writer)
    assert "sections were read" in skills.execute(1, "summarize_file", {"path": str(path)})
    assert any("FINAL WORD" in prompt for prompt in writer.prompts)


def test_summary_problems_are_reported(tmp_path: Path):
    path = tmp_path / "book.md"
    path.write_text("Some text.")

    def broken(prompt: str, max_tokens: int) -> str:
        raise EngineError("No model is loaded.")

    for writer, message in [
        (None, "loaded model"),
        (broken, "No model is loaded"),
        (FakeWriter(answer=""), "no notes"),
        (FakeWriter(limit=10), "too small"),
    ]:
        skills = SkillExecutor(lambda *_: None, write_text=writer)
        with pytest.raises(SkillError, match=message):
            skills.execute(1, "summarize_file", {"path": str(path)})


# ----- in a task -----


def test_one_yes_covers_a_whole_book_and_progress_is_shown(tmp_path: Path):
    store = AgentStore(tmp_path / "agents.sqlite3")
    path = tmp_path / "book.md"
    path.write_text(FILLER * 5000)
    agent = store.save_agent(make_agent(skills=["summarize_file"]))
    model = ScriptedModel([use("summarize_file", path=str(path)), say("Here is the summary.")])
    skills = SkillExecutor(store.add_note, write_text=FakeWriter())
    runner = QuestRunner(store, model, skills)
    quest = runner.start("Summarize the book", [agent.id])
    wait_for_state(runner, quest.id, QuestState.WAITING_APPROVAL)
    runner.decide(quest.id, approve=True)
    done = wait_for_state(runner, quest.id, QuestState.DONE)
    updates = [step.text for step in done.steps if step.agent_name == "shai"]
    assert updates[0].startswith("Reading ") and len(updates) == 11
    assert len(set(updates)) == len(updates)


def test_a_summary_can_be_cancelled_halfway(tmp_path: Path):
    store = AgentStore(tmp_path / "agents.sqlite3")
    path = tmp_path / "book.md"
    path.write_text(FILLER * 5000)
    agent = store.save_agent(make_agent(skills=["summarize_file"]))
    calls = []

    def write(prompt: str, max_tokens: int) -> str:
        calls.append(prompt)
        if len(calls) == 3:
            runner.cancel(quest.id)
        return "Notes."

    skills = SkillExecutor(store.add_note, write_text=write)
    runner = QuestRunner(store, ScriptedModel([use("summarize_file", path=str(path))]), skills)
    quest = runner.start("Summarize the book", [agent.id])
    wait_for_state(runner, quest.id, QuestState.WAITING_APPROVAL)
    runner.decide(quest.id, approve=True)
    wait_for_state(runner, quest.id, QuestState.CANCELLED)
    assert len(calls) == 3


class SmallContextModel(ScriptedModel):
    """Refuses requests whose messages are longer than a real small context."""

    limit = 15_000

    def complete_chat(self, messages, tools, temperature):
        if sum(len(m["content"]) for m in messages) > self.limit:
            raise ContextFullError("too long")
        return super().complete_chat(messages, tools, temperature)


def test_old_parts_are_forgotten_when_the_context_is_full(tmp_path: Path):
    store = AgentStore(tmp_path / "agents.sqlite3")
    path = tmp_path / "book.md"
    path.write_text(FILLER * 1000)
    agent = store.save_agent(make_agent(skills=["read_file"], diligence=5))
    turns = [use("read_file", path=str(path), part=str(n)) for n in range(1, 6)]
    model = SmallContextModel([*turns, say("Read five parts.")])
    runner = QuestRunner(store, model, SkillExecutor(store.add_note))
    quest = runner.start("Read the book", [agent.id])
    for _ in turns:
        wait_for_state(runner, quest.id, QuestState.WAITING_APPROVAL)
        runner.decide(quest.id, approve=True)
        # decide() returns before the task moves on; wait so one yes is not used twice
        while runner.get(quest.id).state is QuestState.WAITING_APPROVAL:
            pass
    done = wait_for_state(runner, quest.id, QuestState.DONE, QuestState.FAILED)
    assert done.state is QuestState.DONE
    results = [m["content"] for m in model.calls[-1] if m["role"] == "tool"]
    assert results[0] == FORGOTTEN_RESULT and "Part 5 of" in results[-1]


# ----- the engine -----


class ReadyEngine(EngineController):
    def _require_ready(self) -> None:
        pass


def engine_answering(status: int, body: dict, sent: list[dict]) -> EngineController:
    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(status, json=body)

    http = httpx.Client(transport=httpx.MockTransport(answer))
    return ReadyEngine("llama-server", "127.0.0.1", 1, Path("/dev/null"), http=http)


def test_engine_writes_text_without_thinking_and_with_a_limit():
    sent: list[dict] = []
    body = {"choices": [{"message": {"content": "Notes."}, "finish_reason": "stop"}]}
    assert engine_answering(200, body, sent).write_text("Read this", 400) == "Notes."
    assert sent[0]["max_tokens"] == 400
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_engine_tells_a_full_context_from_other_errors():
    full = {"error": {"code": 400, "type": "exceed_context_size_error", "message": "too long"}}
    with pytest.raises(ContextFullError):
        engine_answering(400, full, []).complete_chat([], [], 0.2)
    other = {"error": {"code": 400, "type": "invalid_request_error", "message": "bad"}}
    with pytest.raises(httpx.HTTPStatusError):
        engine_answering(400, other, []).complete_chat([], [], 0.2)
    cut = {"choices": [{"message": {"content": "Half a"}, "finish_reason": "length"}]}
    assert engine_answering(200, cut, []).complete_chat([], [], 0.2).cut_off
