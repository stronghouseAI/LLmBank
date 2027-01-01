"""Find Markdown files by a few words of their name, so nobody has to type a book title."""

from __future__ import annotations

import filecmp
from collections.abc import Iterable
from pathlib import Path

from stronghouse.services.converted_books import MARKDOWN_SUFFIXES
from stronghouse.services.skills.text_files import walk_files


def markdown_files(folders: Iterable[Path]) -> list[Path]:
    """Every Markdown file under the folders that exist, newest first."""
    found: dict[Path, float] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in walk_files(folder):
            if path.suffix.lower() in MARKDOWN_SUFFIXES and path.is_file():
                found[path.resolve()] = path.stat().st_mtime
    return sorted(found, key=lambda path: found[path], reverse=True)


def matching(files: list[Path], query: str) -> list[Path]:
    """Files whose name holds every word of `query`, or only the one named exactly that."""
    exact = [path for path in files if _loose(query) in (_loose(path.stem), _loose(path.name))]
    if len(exact) == 1:
        return exact
    words = [_loose(word) for word in query.split()]
    return [path for path in files if all(word in _loose(path.name) for word in words)]


def without_copies(files: list[Path]) -> list[Path]:
    """Keep the first of files with the same name and the same contents."""
    kept: list[Path] = []
    for path in files:
        twins = (other for other in kept if other.name == path.name)
        if not any(filecmp.cmp(path, other, shallow=False) for other in twins):
            kept.append(path)
    return kept


def _loose(name: str) -> str:
    """Lower case letters and digits only, so quotes, dashes and underscores never matter."""
    return "".join(char for char in name.casefold() if char.isalnum())
