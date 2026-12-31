"""What private mode promises, and the sentences people see about it (ADR 0020)."""

from __future__ import annotations

PRIVATE_ON = (
    "Private mode is on: chats are not saved, shai does not go online,"
    " and new jobs and agent tasks are off."
)
PRIVATE_OFF = "Private mode is off."
# The parts outside shai's reach. Shown wherever private mode is turned on.
PRIVATE_LIMITS = (
    "It covers shai's own Chat page and terminal chat. It does not change your browser's"
    " history or sync, or llama.cpp's own web page, which keeps its chats in the browser."
    " Downloads, jobs and tasks already started will finish."
)
OFFLINE_REASON = "Private mode is on, so shai stays offline. Turn it off to go online."


def saved_work_reason(what: str) -> str:
    """Why work that is always written to disk ("Jobs", "Agent tasks") cannot start now."""
    return f"{what} are saved on disk, so they are off in private mode. Turn it off to use them."
