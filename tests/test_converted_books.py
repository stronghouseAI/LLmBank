"""One copy per book: a newly converted book is read instead of its old Markdown."""

from pathlib import Path

import pytest

from stronghouse.cli import commands
from stronghouse.config import load_settings
from stronghouse.services.book_checker import BookChecker
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.notes_folder import NotesFolder
from stronghouse.services.skills.books import find_passages


@pytest.fixture
def library(tmp_path: Path) -> tuple[Path, Path]:
    old, new = tmp_path / "ingest", tmp_path / "converted"
    old.mkdir()
    new.mkdir()
    (old / "Crypto.md").write_text("Breaking the cipher takes 2256 operations.")
    (old / "Python.md").write_text("A cipher written in Python.")
    (new / "Crypto.md").write_text("Breaking the cipher takes 2^256 operations.")
    return old, new


def test_search_uses_the_converted_copy_and_every_other_book(library):
    old, new = library
    found = find_passages({"query": "cipher", "folder": str(old)}, converted=ConvertedBooks(new))
    assert "2^256" in found and "2256" not in found and "written in Python" in found
    assert "Searched 2 text files. 1 of them newly converted from PDF." in found
    assert str(new / "Crypto.md") in found


def test_a_folder_holding_both_copies_gives_each_book_once(library):
    old, new = library
    files = [old / "Crypto.md", old / "Python.md", new / "Crypto.md"]
    assert ConvertedBooks(new).prefer(files) == [new / "Crypto.md", old / "Python.md"]


@pytest.mark.parametrize("folder", [None, Path("/nowhere")])
def test_nothing_changes_without_converted_books(library, folder):
    files = [library[0] / "Crypto.md"]
    assert ConvertedBooks(folder).prefer(files) == files


def test_book_check_reads_the_converted_copy_under_the_same_title(library, tmp_path):
    old, new = library
    checker = BookChecker(
        old, NotesFolder(tmp_path / "notes"), engine=None, open_web=None,
        is_private=lambda: False, notify=lambda *_: None, books_per_run=1,
        converted=ConvertedBooks(new),
    )  # fmt: skip
    assert checker._books() == {"Crypto": new / "Crypto.md", "Python": old / "Python.md"}


def test_shai_read_opens_the_converted_copy_without_asking(library, capsys):
    old, new = library
    env = {
        "STRONGHOUSE_DATA_DIR": str(old.parent / "data"),
        "STRONGHOUSE_READ_DIRS": str(old.parent),
        "STRONGHOUSE_CONVERTED_BOOKS_DIR": str(new),
    }
    assert commands.run(["read", "crypto"], load_settings(env)) == 0
    assert "2^256" in capsys.readouterr().out
