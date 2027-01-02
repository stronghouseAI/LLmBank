"""Find and read text files for the file and book skills."""

from __future__ import annotations

import difflib
import os
from collections.abc import Iterator
from pathlib import Path

from stronghouse.services.skills.common import SkillError

# Far larger than any book as text, and small enough to hold in memory.
MAX_TEXT_BYTES = 64 * 1024 * 1024
_SNIFF_BYTES = 4096
_SKIPPED_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".cache"}
# Models often type a plain quote or dash where the file name has a curly or long one.
_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-"})  # fmt: skip


def walk_files(folder: Path) -> Iterator[Path]:
    """Every file under a folder in a stable order, skipping caches and code internals.

    Raises:
        SkillError: if there is no such folder (os.walk would just find nothing).
    """
    if not folder.is_dir():
        raise SkillError(f"{folder} is not a folder.")
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        yield from (Path(root) / name for name in sorted(files))


def is_text(path: Path) -> bool:
    with path.open("rb") as stream:
        return b"\0" not in stream.read(_SNIFF_BYTES)


def read_text(path: Path) -> str:
    """The whole text of a file, up to MAX_TEXT_BYTES, which it says if it cut there."""
    with path.open("rb") as stream:
        data = stream.read(MAX_TEXT_BYTES + 1)
    if path.suffix.lower() == ".pdf" or data.startswith(b"%PDF"):
        raise SkillError("This is a PDF. Use the Read PDF skill instead.")
    text = data[:MAX_TEXT_BYTES].decode("utf-8", errors="replace")
    if len(data) > MAX_TEXT_BYTES:
        text += f"\n[... file truncated after {MAX_TEXT_BYTES} bytes]"
    return text


def existing_file(path: Path) -> Path:
    """The file at `path`, allowing for quotes and dashes typed differently.

    Raises:
        SkillError: if there is no such file, naming similar ones in the same folder.
    """
    if path.is_file():
        return path
    if path.is_dir():
        raise SkillError(f"{path} is a folder, not a file.")
    if not path.parent.is_dir():
        raise SkillError(f"{path} does not exist.")
    names = [p.name for p in path.parent.iterdir() if p.is_file()]
    same = [name for name in names if _plain(name) == _plain(path.name)]
    if len(same) == 1:
        return path.parent / same[0]
    similar = difflib.get_close_matches(path.name, names, n=3, cutoff=0.5)
    hint = " Did you mean: " + "; ".join(similar) + "?" if similar else ""
    raise SkillError(f"{path} does not exist.{hint}")


def _plain(name: str) -> str:
    return name.translate(_PLAIN).casefold()
