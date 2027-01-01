"""Keep track of the files a task really saved, by looking at the disk.

The quest runner reports every save attempt here and asks for the verdict at the
end. Nothing in this module trusts what the model wrote. See
docs/adr/0022-checked-file-saves.md.
"""

from __future__ import annotations

import time
from pathlib import Path

from stronghouse.core.save_claims import (
    FileReport,
    SaveAttempt,
    SaveClaim,
    SavedFile,
    summarise,
    warning_for,
)
from stronghouse.services.skills import resolve_path

SAVING_SKILLS = ("write_file", "move_file")
COMMAND_SKILL = "run_command"
# File times can lag slightly behind the clock, so allow this much at the start.
_CLOCK_SLACK_SECONDS = 1.0


class FileReceipts:
    """The saves of one task. Used from that task's thread only."""

    def __init__(self) -> None:
        self._started = time.time() - _CLOCK_SLACK_SECONDS
        self._paths: list[Path] = []
        self._attempt = SaveAttempt.NONE
        self._error = ""
        self._ran_commands = False

    @property
    def was_tried(self) -> bool:
        return self._attempt is not SaveAttempt.NONE

    @property
    def was_denied(self) -> bool:
        return self._attempt is SaveAttempt.DENIED

    def denied(self, skill: str) -> None:
        if skill in SAVING_SKILLS:
            self._attempt = SaveAttempt.DENIED

    def failed(self, skill: str, error: str) -> None:
        if skill in SAVING_SKILLS:
            self._attempt, self._error = SaveAttempt.FAILED, error

    def succeeded(self, skill: str, arguments: dict) -> None:
        """Note a skill that ran without an error."""
        if skill == COMMAND_SKILL:
            self._ran_commands = True
        if skill in SAVING_SKILLS:
            self._attempt = SaveAttempt.SAVED
            self._add(_target(skill, arguments))

    def unbacked(self, claims: list[SaveClaim]) -> list[str] | None:
        """The claimed paths this task did not save; [] if a claim named no path.

        None means every claim holds up. A claimed file that a terminal command
        made counts as saved, and joins the list of saved files.
        """
        missing: list[str] = []
        vague = False
        for claim in claims:
            named = [p for p in claim.paths if not self._backs(p, claim.sentence)]
            folders = [p for p in named if _is_folder(p)]
            missing += [p for p in named if p not in folders and p not in missing]
            if folders or not claim.paths:
                vague = vague or not (self._existing() or self._ran_commands)
        if missing:
            return missing
        return [] if vague else None

    def report(self, claims: list[SaveClaim]) -> FileReport:
        missing = self.unbacked(claims)
        saved = [SavedFile(str(p), p.stat().st_size) for p in self._existing()]
        warning = None if missing is None else warning_for(missing, self._attempt, self._error)
        return FileReport(saved, summarise(saved, self._ran_commands), warning)

    def _backs(self, raw: str, sentence: str) -> bool:
        """True for a real save, also when an unquoted path was cut short at a space."""
        cut_short = any(
            str(path).startswith(f"{raw} ") and str(path) in sentence for path in self._existing()
        )
        return cut_short or self._changed_by_task(raw)

    def _changed_by_task(self, raw: str) -> bool:
        path = resolve_path(raw)
        if path in self._existing():
            return True
        try:
            # ctime also moves on a rename, so files moved by a command count too.
            changed = path.is_file() and path.stat().st_ctime >= self._started
        except (OSError, ValueError):  # e.g. a "path" that is far too long
            return False
        if changed:
            self._add(path)
        return changed

    def _existing(self) -> list[Path]:
        return [path for path in self._paths if path.is_file()]

    def _add(self, path: Path) -> None:
        if path not in self._paths:
            self._paths.append(path)


def _target(skill: str, arguments: dict) -> Path:
    """Where a finished write or move put the file."""
    if skill == "write_file":
        return resolve_path(arguments["path"])
    destination = resolve_path(arguments["destination"])
    inside = destination / resolve_path(arguments["source"]).name
    return inside if inside.exists() else destination


def _is_folder(raw: str) -> bool:
    try:
        return resolve_path(raw).is_dir()
    except (OSError, ValueError):
        return False
