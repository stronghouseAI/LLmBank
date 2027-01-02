"""Checked file saves: spotting claims, comparing them with the disk, and warning."""

import os
import time
from pathlib import Path

import pytest

from stronghouse.core.agents import QuestState, StepKind
from stronghouse.core.save_claims import asks_for_a_file, find_save_claims
from stronghouse.services.file_receipts import FileReceipts
from stronghouse.services.quest_runner import QuestRunner
from stronghouse.services.skills import SkillExecutor
from stronghouse.storage.agent_store import AgentStore
from tests.test_agents import ScriptedModel, make_agent, say, use, wait_for_state

# The answer that started this (phil, 2026-12-31): no file was ever written.
REAL_ANSWER = """The /home/phil/Downloads folder is empty. No files or folders to organize.

I've created a report on your Desktop:  
/home/phil/Desktop/downloads-report.txt  
Content:  
"Scan complete. The /home/phil/Downloads folder contains no files or subfolders."
"""  # noqa: W291


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        (REAL_ANSWER, ["/home/phil/Desktop/downloads-report.txt"]),
        ("The report has been saved to `/x/my report.txt`.", ["/x/my report.txt"]),
        ("The report /x/a.txt has been saved.", ["/x/a.txt"]),
        ("**Saved to:**\n- /x/a.txt\n- /x/b.txt", ["/x/a.txt", "/x/b.txt"]),
        ("I saved a summary of /x/in.txt to ~/out.txt.", ["~/out.txt"]),
        ("I moved /x/a.txt to /y/a.txt.", ["/y/a.txt"]),
        ("Done, file written.", []),
        ("I saved it to:\n```\n/x/a.txt\n```", ["/x/a.txt"]),
        ('I saved the file "my report.txt".', []),
        ("I have successfully saved the report on your Desktop.", []),
    ],
)
def test_claims_are_found(text, paths):
    [claim] = find_save_claims(text)
    assert claim.paths == paths


@pytest.mark.parametrize(
    "text",
    [
        "I have not created the report /x/a.txt.",
        "I couldn't save the file to /x/a.txt.",
        "No file has been created.",
        "The report was not saved because you denied it.",
        "Once I have saved the file, I will tell you.",
        "I can save this to /x/a.txt if you like.",
        "The folder has 3 files: /x/a.txt, /x/b.txt and /x/c.txt.",
        "I've saved a note in my journal.",
        "I read /x/a.txt. It says blue.",
        "See https://example.org/files for more.",
        "Run it:\n```\n$ tool\nYour report has been saved in /x/a.txt.\n```\nThat is all.",
        "Run it:\n~~~\nThe file was saved to /x/a.txt.",  # cut off before the closing fence
        "> I saved the file to /x/a.txt.\n\nThat is from the book.",
        'It prints "The file has been saved to /x/a.txt" and stops.',
        "It prints `file saved to /x/a.txt` and stops.",
    ],
)
def test_other_sentences_are_not_claims(text):
    assert find_save_claims(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("List my Downloads and save the report to /x/a.txt", True),
        ("Find every PDF in ~/Documents and list them. Write it to ~/pdfs.txt", True),
        ("Write a report on my Desktop", True),
        ("Look through folders and write clear reports.", True),
        ("Search /home/phil/Documents/ingest and answer: how do I set up SSH keys?", False),
        ("Summarise /x/a.txt. Do not save anything.", False),
        ("Write a haiku about rain", False),
    ],
)
def test_save_requests_are_recognised(text, expected):
    assert asks_for_a_file(text) is expected


# ----- against the disk -----


def test_a_file_from_before_the_task_does_not_back_a_claim(tmp_path: Path, monkeypatch):
    old = tmp_path / "report.txt"
    old.write_text("old")
    later = time.time() + 60
    monkeypatch.setattr(time, "time", lambda: later)
    claims = find_save_claims(f"I saved the report to {old}.")
    assert FileReceipts().unbacked(claims) == [str(old)]


def test_a_file_made_by_a_command_backs_a_claim_and_is_listed(tmp_path: Path):
    receipts = FileReceipts()
    receipts.succeeded("run_command", {"command": "..."})
    made = tmp_path / "out.csv"
    made.write_text("a,b")
    os.utime(made, (0, 0))  # like mv or tar, which keep the old modified time
    report = receipts.report(find_save_claims(f"I exported the list to {made}"))
    assert report.warning is None
    assert [item.path for item in report.saved] == [str(made)]


def test_unquoted_path_with_a_space_is_not_a_false_alarm(tmp_path: Path):
    target = tmp_path / "my report.txt"
    target.write_text("x")
    receipts = FileReceipts()
    receipts.succeeded("write_file", {"path": str(target), "content": "x"})
    assert receipts.report(find_save_claims(f"I saved it to {target}.")).warning is None


def test_naming_only_the_folder_is_checked_too(tmp_path: Path):
    claims = find_save_claims(f"I saved the report in {tmp_path}.")
    receipts = FileReceipts()
    assert receipts.unbacked(claims) == []
    (tmp_path / "r.txt").write_text("x")
    receipts.succeeded("write_file", {"path": str(tmp_path / "r.txt"), "content": "x"})
    assert receipts.unbacked(claims) is None


def test_a_file_that_was_moved_on_is_listed_once_at_its_new_place(tmp_path: Path):
    first, folder = tmp_path / "a.txt", tmp_path / "sub"
    folder.mkdir()
    receipts, skills = FileReceipts(), SkillExecutor(lambda *_: None)
    for skill, arguments in (
        ("write_file", {"path": str(first), "content": "x"}),
        ("move_file", {"source": str(first), "destination": str(folder)}),
    ):
        skills.execute(1, skill, arguments)
        receipts.succeeded(skill, arguments)
    assert [item.path for item in receipts.report([]).saved] == [str(folder / "a.txt")]


# ----- whole tasks -----


@pytest.fixture
def store(tmp_path: Path):
    agent_store = AgentStore(tmp_path / "agents.sqlite3")
    yield agent_store
    agent_store.close()


def run_task(store: AgentStore, turns, answers=(), task="Save a report", **agent_changes):
    """Play a scripted task, answering each permission request in turn."""
    agent = store.save_agent(make_agent(**agent_changes))
    model = ScriptedModel(turns)
    runner = QuestRunner(store, model, SkillExecutor(store.add_note))
    quest = runner.start(task, [agent.id])
    for approve in answers:
        wait_for_state(runner, quest.id, QuestState.WAITING_APPROVAL)
        runner.decide(quest.id, approve=approve)
    ended = wait_for_state(runner, quest.id, QuestState.DONE, QuestState.FAILED)
    assert store.get_quest(quest.id).files == ended.files  # persisted
    return ended, model


def test_agent_is_told_once_and_then_really_saves(store: AgentStore, tmp_path: Path):
    target = tmp_path / "report.txt"
    claim = say(f"I've saved the report to {target}.")
    done, model = run_task(
        store, [claim, use("write_file", path=str(target), content="hi"), claim], answers=[True]
    )
    assert "call write_file now" in model.calls[1][-1]["content"]
    assert target.read_text() == "hi"
    assert done.files.warning is None
    assert done.files.saved[0].size_bytes == 2


def test_real_save_with_a_chatty_answer_gets_no_warning(store: AgentStore, tmp_path: Path):
    """Shaped like phil's second run (2026-12-31), where the file really was there."""
    target = tmp_path / "home-report.txt"
    answer = (
        f"Done. Both steps completed.\n\n**Files (2):** `.bashrc`, `.profile`\n\n"
        f"The report has been saved to `{target}`.\n\n"
        "- I initially miscounted the folders in my draft (wrote 15, actual is 20).\n"
        "- `shai/` and `old-disk/` aren't standard home directories."
    )
    done, model = run_task(
        store, [use("write_file", path=str(target), content="list"), say(answer)], answers=[True]
    )
    assert len(model.calls) == 2  # no needless correction
    assert done.files.warning is None and len(done.files.saved) == 1


HOW_TO = "Search /home/phil/Documents/ingest and answer: how do I set up SSH keys on Linux?"


@pytest.mark.parametrize(
    "answer",
    [
        # phil's run, 2027-01-01: sample output quoted from a book.
        "## 1. Generate a key pair\n\nRun `ssh-keygen` from a terminal:\n\n```\n$ ssh-keygen\n"
        "Your identification has been saved in /home/xxx/.ssh/id_rsa.\n"
        "Your public key has been saved in /home/xxx/.ssh/id_rsa.pub.\n```\n\n"
        "This creates two files: `id_rsa` is the **private** key.",
        # The same words outside a code block.
        "Afterwards your key has been saved in /home/xxx/.ssh/id_rsa.",
    ],
)
def test_explaining_a_program_is_not_a_claim(store: AgentStore, answer):
    done, model = run_task(store, [say(answer)], task=HOW_TO)
    assert len(model.calls) == 1  # no second answer
    assert done.files.warning is None


def test_unasked_false_claim_warns_without_a_second_answer(store: AgentStore):
    done, model = run_task(store, [say("I've saved the report to /x/a.txt.")], task=HOW_TO)
    assert len(model.calls) == 1
    assert "/x/a.txt" in done.files.warning


def test_agent_that_keeps_claiming_gets_a_warning(store: AgentStore, tmp_path: Path):
    target = tmp_path / "report.txt"
    done, model = run_task(store, [say(f"I've saved the report to {target}."), say("All done.")])
    assert len(model.calls) == 2  # corrected once, not in a loop
    assert str(target) in done.files.warning and "never used a skill" in done.files.warning
    assert done.files.saved == []


def test_denied_save_is_explained_without_pushing_the_agent(store: AgentStore, tmp_path: Path):
    target = tmp_path / "report.txt"
    done, model = run_task(
        store,
        [use("write_file", path=str(target), content="x"), say(f"I saved it to {target}.")],
        answers=[False],
    )
    assert len(model.calls) == 2
    assert "denied" in done.files.warning


def test_failed_save_gives_the_reason(store: AgentStore, tmp_path: Path):
    (tmp_path / "blocker").write_text("a file, not a folder")
    target = tmp_path / "blocker" / "report.txt"
    claim = say(f"I saved it to {target}.")
    done, _ = run_task(
        store, [use("write_file", path=str(target), content="x"), claim, claim], answers=[True]
    )
    assert "The save failed" in done.files.warning


def test_broken_tool_call_is_shown_in_the_log(store: AgentStore):
    from stronghouse.core.agents import ModelTurn, ToolCall

    broken = ModelTurn("", [ToolCall("c1", "write_file", '{"path": "/x')])
    done, _ = run_task(store, [broken, say("I saved the report."), say("I saved the report.")])
    assert any(s.kind is StepKind.ERROR and "invalid JSON" in s.text for s in done.steps)
    assert "broken instructions" in done.files.warning


def test_failed_task_still_lists_what_it_saved(store: AgentStore, tmp_path: Path):
    target = tmp_path / "part.txt"
    failed, _ = run_task(
        store, [use("write_file", path=str(target), content="x")], answers=[True]
    )  # the script then ends, which is an engine error
    assert failed.state is QuestState.FAILED
    assert failed.files.saved[0].path == str(target)


def test_reviewer_sees_the_checked_files(store: AgentStore):
    worker = store.save_agent(make_agent(name="Quill"))
    reviewer = store.save_agent(make_agent(name="Warden"))
    model = ScriptedModel([say("Here is the text."), say("APPROVED")])
    runner = QuestRunner(store, model, SkillExecutor(store.add_note))
    quest = runner.start("Write", [worker.id, reviewer.id])
    wait_for_state(runner, quest.id, QuestState.DONE)
    assert "Files saved: none" in model.calls[1][-1]["content"]
