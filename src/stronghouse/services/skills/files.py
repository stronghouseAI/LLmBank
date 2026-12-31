"""File skills: read, list, search, write and move. All need the user's approval."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from stronghouse.core.text_parts import part_starts, part_text
from stronghouse.services.skills.common import SkillError, resolve_path
from stronghouse.services.skills.text_files import (
    MAX_TEXT_BYTES,
    existing_file,
    is_text,
    read_text,
    walk_files,
)

log = logging.getLogger(__name__)

# One read of a long file. Small enough that a search and a few reads fit in 8,192 tokens.
READ_PART_CHARS = 6000
MAX_LISTED_ENTRIES = 200
MAX_SEARCH_RESULTS = 50


def read_file(args: dict) -> str:
    """A short file in full, or one numbered part of a long one (the first by default)."""
    text = read_text(existing_file(resolve_path(args["path"])))
    starts = part_starts(text, READ_PART_CHARS)
    number = _part_number(args.get("part"), len(starts))
    if len(starts) == 1:
        return text
    more = f" Use part={number + 1} to read on." if number < len(starts) else " This is the end."
    return f"[Part {number} of {len(starts)}.{more}]\n{part_text(text, starts, number)}"


def _part_number(raw: object, parts: int) -> int:
    if raw is None or not str(raw).strip():
        return 1
    try:
        number = int(str(raw).strip())
    except ValueError as error:
        raise SkillError(f"part must be a whole number, not {raw!r}.") from error
    if not 1 <= number <= parts:
        raise SkillError(f"There is no part {number}. This file has {parts} part(s).")
    return number


def list_folder(args: dict) -> str:
    folder = resolve_path(args["path"])
    entries = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries[:MAX_LISTED_ENTRIES]]
    if len(entries) > MAX_LISTED_ENTRIES:
        lines.append(f"[... and {len(entries) - MAX_LISTED_ENTRIES} more]")
    return "\n".join(lines) or "(empty folder)"


def search_files(args: dict) -> str:
    folder = resolve_path(args["folder"])
    query = str(args["query"]).lower()
    if not query:
        raise SkillError("The search query is empty.")
    matches: list[str] = []
    too_big = 0
    for path in walk_files(folder):
        if query in path.name.lower() or _file_contains(path, query):
            matches.append(str(path))
            if len(matches) >= MAX_SEARCH_RESULTS:
                return "\n".join(matches) + "\n[... more results not shown]"
        elif _is_too_big(path):
            too_big += 1
    found = "\n".join(matches) or "No matches."
    if too_big:
        found += f"\n[{too_big} very large files were searched by name only]"
    return found


def write_file(args: dict) -> str:
    path = resolve_path(args["path"])
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"


def move_file(args: dict) -> str:
    source = resolve_path(args["source"])
    destination = resolve_path(args["destination"])
    if not source.exists():
        raise SkillError(f"{source} does not exist.")
    if destination.is_dir():
        destination = destination / source.name
    if destination.exists():
        # Never overwrite: an agent mistake here would silently lose a file.
        raise SkillError(f"{destination} already exists. Choose another name.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    return f"Moved {source} to {destination}"


def _file_contains(path: Path, query: str) -> bool:
    try:
        if not path.is_file() or _is_too_big(path) or not is_text(path):
            return False
        return query in read_text(path).lower()
    except (OSError, SkillError):  # unreadable, or a PDF
        return False


def _is_too_big(path: Path) -> bool:
    try:
        return path.stat().st_size > MAX_TEXT_BYTES
    except OSError:
        return False
