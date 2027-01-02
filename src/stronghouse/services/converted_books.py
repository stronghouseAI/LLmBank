"""Use the better copy of a book that was converted again from its PDF.

The old Markdown stays where it is, so both copies of a title exist. Everything that reads
books asks here, and only ever sees one of them. See docs/adr/0026-one-copy-per-book.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

MARKDOWN_SUFFIXES = {".md", ".markdown"}


class ConvertedBooks:
    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder

    def prefer(self, files: Iterable[Path]) -> list[Path]:
        """The same books in the same order, each title with a converted copy replaced by
        that copy and listed once."""
        copies = self._copies()
        chosen: dict[Path, None] = {}
        for path in files:
            is_book = path.suffix.lower() in MARKDOWN_SUFFIXES
            chosen[copies.get(path.stem, path) if is_book else path] = None
        return list(chosen)

    def holds(self, path: Path) -> bool:
        return self._folder is not None and path.parent == self._folder

    def _copies(self) -> dict[str, Path]:
        if self._folder is None or not self._folder.is_dir():
            return {}
        return {
            path.stem: path
            for path in sorted(self._folder.iterdir())
            if path.suffix.lower() in MARKDOWN_SUFFIXES and path.is_file()
        }
