"""The latest terminal reply, kept as one Markdown file (overwritten each time).

A phone cannot easily select text in a terminal, so the remote offers this file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def save_last_answer(path: Path, question: str, answer: str) -> None:
    """Keep this reply, readable by its owner only. A failure never breaks the chat."""
    if not answer.strip():
        return
    text = f"> {' '.join(question.split())}\n\n{answer.strip()}\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as error:
        log.warning("could not keep the last answer: %s", error)


def read_last_answer(path: Path) -> str:
    """The saved reply, or "" if there is none yet."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
