"""The book check's own folder: the only place it can write. See docs/adr/0025-book-check.md."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from stronghouse.core.book_points import Point
from stronghouse.core.book_queue import BookRecord

NOTES_SUFFIX = ".notes.md"
_STATE_FILE = "state.json"
_REPORT_PREFIX = "report-"


class NotesError(RuntimeError):
    """The notes could not be read, or a write was refused."""


@dataclass
class CheckState:
    weekly: bool = False
    last_finished: str | None = None
    books: dict[str, BookRecord] = field(default_factory=dict)


class NotesFolder:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._folder

    def write(self, name: str, text: str) -> Path:
        """Write a file directly inside the folder, all at once or not at all.

        Raises:
            NotesError: if `name` is anything but a plain file name.
        """
        if not name or name != Path(name).name or name in (".", "..") or "\0" in name:
            raise NotesError(f"Refused to write outside the notes folder: {name!r}")
        self._folder.mkdir(parents=True, exist_ok=True)
        target = self._folder / name
        handle, temporary = tempfile.mkstemp(dir=self._folder, prefix=".writing-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(text)
            # Replaces a link that someone put there, rather than writing through it.
            os.replace(temporary, target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return target

    def write_notes(self, title: str, text: str) -> Path:
        return self.write(title + NOTES_SUFFIX, text)

    def write_report(self, date: str, text: str) -> Path:
        """A second report on the same day gets its own file."""
        name, number = f"{_REPORT_PREFIX}{date}.md", 1
        while (self._folder / name).exists():
            number += 1
            name = f"{_REPORT_PREFIX}{date}-{number}.md"
        return self.write(name, text)

    def latest_report(self) -> Path | None:
        reports = self._folder.glob(f"{_REPORT_PREFIX}*.md")
        return max(reports, key=lambda path: path.stat().st_mtime_ns, default=None)

    def notes_path(self, title: str) -> Path:
        return self._folder / (title + NOTES_SUFFIX)

    def load(self) -> CheckState:
        """What earlier checks found.

        Raises:
            NotesError: if the file is damaged; starting over silently would lose notes.
        """
        path = self._folder / _STATE_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            books = {
                title: BookRecord(
                    book["checked"], book["size"], [Point(**point) for point in book["points"]]
                )
                for title, book in data["books"].items()
            }
            return CheckState(data["weekly"] is True, data["last_finished"], books)
        except FileNotFoundError:
            return CheckState()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise NotesError(
                f"{path} is damaged ({error}). Move it away to start the book check afresh."
            ) from error

    def save_weekly(self, on: bool) -> None:
        with self._lock:
            state = self.load()
            state.weekly = on
            self._save(state)

    def save_finished(self, when: str) -> None:
        with self._lock:
            state = self.load()
            state.last_finished = when
            self._save(state)

    def save_book(self, title: str, record: BookRecord) -> None:
        with self._lock:
            state = self.load()
            state.books[title] = record
            self._save(state)

    def points(self, title: str) -> list[Point]:
        """The notes on one book; none if there are none or they cannot be read."""
        try:
            record = self.load().books.get(title)
        except NotesError:
            return []
        return record.points if record else []

    def _save(self, state: CheckState) -> None:
        self.write(_STATE_FILE, json.dumps(asdict(state), indent=1, ensure_ascii=False))
