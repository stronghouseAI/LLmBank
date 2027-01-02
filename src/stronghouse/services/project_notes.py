"""Projects are folders of Markdown files: <projects dir>/<name>/**/*.md. Read only."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from stronghouse.core.project_docs import Section, split_sections

MAX_FILE_BYTES = 1_000_000
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
log = logging.getLogger(__name__)


def list_projects(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and _NAME.fullmatch(p.name))


def load_sections(root: Path, name: str) -> list[Section]:
    """Every section of the project's notes; [] if there are none.

    A link pointing outside the project is skipped, so only what is in the folder is read.
    """
    if name not in list_projects(root):
        return []
    folder = (root / name).resolve()
    sections: list[Section] = []
    for path in sorted(folder.rglob("*.md")):
        try:
            if not path.resolve().is_relative_to(folder) or path.stat().st_size > MAX_FILE_BYTES:
                log.warning("skipped a note: outside the project or too big")
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            log.warning("could not read a note: %s", error)
            continue
        sections += split_sections(path.relative_to(folder).as_posix(), text)
    return sections
