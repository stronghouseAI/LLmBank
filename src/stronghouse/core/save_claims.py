"""Spot when an agent's answer says it saved a file, and word what really happened.

Small local models sometimes write "I've saved the report" without ever calling a
tool. These are the pure text rules; services/file_receipts.py compares them with
the disk. See docs/adr/0022-checked-file-saves.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

_SAVED = r"(?:saved|created|written|wrote|exported|generated|stored|placed|put)"
_MOVED = r"(?:moved|copied|renamed)"
_ADVERBS = r"(?:(?:now|also|then|just|already|successfully)\s+)*"
_CLAIM = re.compile(
    rf"""(?:
        \bI(?:\s+have|['\u2019]ve)?\s+{_ADVERBS}(?P<first>{_SAVED}|{_MOVED})\b
      | \b(?:has|have)\s+{_ADVERBS}been\s+{_ADVERBS}(?P<perfect>{_SAVED}|{_MOVED})\b
      | \b(?:is|are|was|were)\s+{_ADVERBS}(?P<passive>saved|written|exported|stored)\b
      | \b(?:was|were)\s+successfully\s+(?P<success>{_SAVED}|{_MOVED})\b
      | ^[\s\W]*(?:successfully\s+)?(?P<leading>saved|created|wrote|exported|moved|copied)\b
      | \b(?:file|report|list|summary|document|results?)\s+(?P<short>saved|written|exported)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# Before the verb, these turn a claim into its opposite or into a condition.
_NOT_A_CLAIM = re.compile(
    r"\b(?:no|not|none|nothing|never|neither|if|once|until|when|unless|cannot)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
# Without a path, the sentence must at least be about a file, not e.g. a journal note.
_FILE_WORDS = re.compile(
    r"\b(?:files?|reports?|documents?|desktop|downloads|folder)\b|\.\w{2,4}\b", re.IGNORECASE
)
_OTHER_PLACES = re.compile(r"\b(?:notes?|journal|clipboard)\b(?!\.\w)", re.IGNORECASE)
_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_PATH = re.compile(
    r"""(?P<quote>[`"'])(?P<quoted>~?/[^`"'\n]+)(?P=quote)|(?<![\w/.:~])(?P<bare>~?/[^\s`"'*<>|]+)"""
)
_INPUT_PATH = re.compile(r"\b(?:of|from|about|for|reading)\s+[\W_]*$", re.IGNORECASE)
_LIST_LINE = re.compile(r"^[\s\W\d]*~?/")
# Text the agent shows rather than says: code blocks (also unclosed), quotes, sample output.
_FENCE = re.compile(
    r"^[ \t]*(?P<mark>`{3,}|~{3,})[^\n]*\n(?P<body>.*?)(?:^[ \t]*(?P=mark)[^\n]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_BLOCK_QUOTE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)
_INLINE_QUOTE = re.compile(
    r"""`(?!~?/)[^`\n]*\s[^`\n]*`|"(?!~?/)[^"\n]*\s[^"\n]*"|\u201c[^\u201d\n]*\s[^\u201d\n]*\u201d"""
)
_IMPERSONAL = ("perfect", "passive", "success")  # groups of _CLAIM
_SAVE_REQUEST = re.compile(
    r"\bsav(?:e|ing)\b|\b(?:write|create|make|generate|export|store|put|move|copy|rename)\b"
    r"(?=.*(?:\b(?:files?|reports?|documents?|desktop|downloads|folder)\b|\.\w{2,4}\b|~?/\w))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SaveClaim:
    """One statement that something was saved. `paths` is empty when it named none.

    `impersonal` marks "it has been saved", which can also describe what a program
    does, unlike "I saved it".
    """

    sentence: str
    paths: list[str] = field(default_factory=list)
    impersonal: bool = False


class SaveAttempt(StrEnum):
    """How the agent's latest try at saving a file ended."""

    NONE = "none"
    DENIED = "denied"
    FAILED = "failed"
    SAVED = "saved"


@dataclass(frozen=True)
class SavedFile:
    path: str
    size_bytes: int


@dataclass(frozen=True)
class FileReport:
    """What a task really left on disk, and a warning when the agent said otherwise."""

    saved: list[SavedFile]
    summary: str
    warning: str | None = None


def find_save_claims(text: str) -> list[SaveClaim]:
    """Statements in `text` that a file was saved, created, moved or copied.

    Code blocks and quoted text are skipped: they show something, they do not claim it.
    """
    claims = []
    for sentence in _sentences(_without_quoted_text(text)):
        found = _CLAIM.search(sentence)
        if not found or _NOT_A_CLAIM.search(sentence[: found.end()]):
            continue
        kind, verb = next((name, word) for name, word in found.groupdict().items() if word)
        paths = _paths_after(sentence, found.end(), moved=bool(re.fullmatch(_MOVED, verb, re.I)))
        about_a_file = _FILE_WORDS.search(sentence) and not _OTHER_PLACES.search(sentence)
        if paths or about_a_file:
            claims.append(SaveClaim(sentence.strip(), paths, kind in _IMPERSONAL))
    return claims


def asks_for_a_file(text: str) -> bool:
    """True when a task, or an agent's job, asks for something to be saved."""
    return any(
        not _NOT_A_CLAIM.search(sentence[: found.start()])
        for sentence in _BREAK.split(text)
        if (found := _SAVE_REQUEST.search(sentence))
    )


def _without_quoted_text(text: str) -> str:
    text = _FENCE.sub(_paths_only, text)
    return _INLINE_QUOTE.sub(" ", _BLOCK_QUOTE.sub("", text))


def _paths_only(fence: re.Match) -> str:
    """Keep a code block that only lists paths, as in "I saved it to:" and then the path."""
    lines = [line for line in fence["body"].splitlines() if line.strip()]
    return "\n".join(lines) if all(_LIST_LINE.match(line) for line in lines) else ""


def _sentences(text: str) -> list[str]:
    """Split into sentences, keeping a "Saved to:" line together with the paths under it."""
    sentences: list[str] = []
    for part in _BREAK.split(text):
        part = part.strip()
        if not part:
            continue
        open_list = sentences and (
            sentences[-1].rstrip("*_ ").endswith(":") or "\n" in sentences[-1]
        )
        if open_list and _LIST_LINE.match(part):
            sentences[-1] += "\n" + part
        else:
            sentences.append(part)
    return sentences


def _paths_after(sentence: str, start: int, moved: bool) -> list[str]:
    paths = []
    for match in _PATH.finditer(sentence):
        if _INPUT_PATH.search(sentence[: match.start()]):
            continue
        # "The report /x/y.txt has been saved" names its path before the verb.
        if match.start() >= start or not _PATH.search(sentence, start):
            paths.append(match["quoted"] or match["bare"].rstrip(".,;:!?)]}"))
    return paths[-1:] if moved else paths  # a moved file's old path is meant to be gone


def summarise(saved: list[SavedFile], ran_commands: bool) -> str:
    """The "files saved" lines shown under every task."""
    if saved:
        lines = [f"  {item.path} ({_size(item.size_bytes)})" for item in saved]
        return "\n".join(["Files saved (checked on disk):", *lines])
    if ran_commands:
        return "Files saved: none seen. Files made by a terminal command are not tracked."
    return "Files saved: none"


def warning_for(missing: list[str], attempt: SaveAttempt, error: str = "") -> str:
    """Say plainly that a claimed save did not happen, and why if that is known.

    `missing` holds the claimed paths that are not there; empty means no path was named.
    """
    what = ", ".join(missing) if missing else "a file"
    reasons = {
        SaveAttempt.NONE: "It never used a skill that saves files.",
        SaveAttempt.DENIED: "The save was denied when it asked for permission.",
        SaveAttempt.FAILED: f"The save failed: {error}",
        SaveAttempt.SAVED: "What it did save is listed below.",
    }
    return f"The agent said it saved {what}, but this task did not save it. {reasons[attempt]}"


def correction_prompt(missing: list[str]) -> str:
    """Sent to the agent once, so it can do the save it only talked about."""
    what = ", ".join(missing) if missing else "The file you mentioned"
    return (
        f"The app checked the disk: {what} was not saved by you. Writing about a file does not "
        "save it. If the task needs the file, call write_file now. If not, answer again "
        "without saying that you saved it."
    )


def _size(size_bytes: int) -> str:
    if size_bytes == 0:
        return "empty"
    return f"{size_bytes} bytes" if size_bytes < 1024 else f"{size_bytes / 1024:.1f} KB"
