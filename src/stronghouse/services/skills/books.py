"""Book skills: find the passages that answer a question, and summarise a whole book.

Everything is read from disk on this computer and, for summaries, by the loaded local
model. See docs/adr/0023-reading-books.md.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import httpx

from stronghouse.core import book_summary
from stronghouse.core.passages import WINDOW_CHARS, Passage, PassageRanker, passage_from
from stronghouse.core.text_parts import part_at, part_starts, split_text
from stronghouse.services.engine import ContextFullError, EngineError
from stronghouse.services.skills.common import SkillError, resolve_path
from stronghouse.services.skills.files import READ_PART_CHARS
from stronghouse.services.skills.text_files import existing_file, read_text, walk_files

MAX_PASSAGES = 5
BOOK_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".rst", ".org", ".adoc"}

# Called with (sections read, sections in total); may raise to stop the summary.
Progress = Callable[[int, int], None]


class TextWriter(Protocol):
    def __call__(self, prompt: str, max_tokens: int) -> str: ...


def find_passages(args: dict) -> str:
    query = str(args["query"])
    ranker = PassageRanker(query)
    if not ranker.terms:
        raise SkillError("The question has no words to search for. Use the topic's key words.")
    books, pdfs = _books_in(resolve_path(args["folder"]))
    unreadable = 0
    for path in books:
        try:
            ranker.add(str(path), path.stem, read_text(path))
        except (OSError, SkillError):
            unreadable += 1
    searched = _searched_line(len(books) - unreadable, unreadable, pdfs)
    best = ranker.best(MAX_PASSAGES)
    if not best:
        return f"No passages match. {searched} Try other words for the same thing."
    lines = [f"Best matches for: {query}. {searched}"]
    for number, ranked in enumerate(best, start=1):
        text = read_text(Path(ranked.source))
        starts = part_starts(text, READ_PART_CHARS)
        passage = passage_from(text, ranked)
        part = part_at(starts, passage.offset + WINDOW_CHARS // 2)
        lines.append(_format(number, passage, part, len(starts)))
    lines.append(
        "In your answer, name the book and part each fact came from. "
        "If these passages do not answer the question, say so."
    )
    return "\n\n".join(lines)


def _books_in(target: Path) -> tuple[list[Path], int]:
    """The books to search, and how many PDFs were passed over."""
    if not target.is_dir():
        return [existing_file(target)], 0
    files = list(walk_files(target))
    books = [path for path in files if path.suffix.lower() in BOOK_SUFFIXES]
    return books, sum(path.suffix.lower() == ".pdf" for path in files)


def _searched_line(searched: int, unreadable: int, pdfs: int) -> str:
    line = f"Searched {searched} text file{'' if searched == 1 else 's'}."
    if unreadable:
        line += f" {unreadable} could not be read."
    if pdfs:
        line += f" Skipped {pdfs} PDFs, which this cannot search."
    return line


def _format(number: int, passage: Passage, part: int, parts: int) -> str:
    section = f'\nSection: "{passage.heading}"' if passage.heading else ""
    return (
        f"[{number}] {Path(passage.source).stem}, part {part} of {parts}{section}\n"
        f"File: {passage.source}\n{passage.text}"
    )


class BookSummarizer:
    """Reads a whole text section by section with the loaded model."""

    def __init__(self, write_text: TextWriter | None) -> None:
        self._write_text = write_text

    def summarize_file(self, args: dict, on_progress: Progress) -> str:
        path = existing_file(resolve_path(args["path"]))
        focus = str(args.get("focus") or "").strip()
        text = read_text(path)
        if not text.strip():
            raise SkillError(f"{path} is empty.")
        sections = split_text(text, book_summary.SECTION_CHARS)
        notes: list[str] = []
        silent = 0
        for number, section in enumerate(sections, start=1):
            on_progress(number - 1, len(sections))

            def prompt(piece: str, number: int = number) -> str:
                return book_summary.section_prompt(path.stem, number, len(sections), piece, focus)

            note = self._note(prompt, section, book_summary.NOTE_TOKENS)
            silent += not note
            if note:
                notes.append(f"Section {number}: {note}")
        on_progress(len(sections), len(sections))
        if not notes:
            raise SkillError("The model wrote no notes. Try a model that can answer directly.")
        summary = self._combine(path.stem, notes, focus, on_progress, len(sections))
        read = f"All {len(sections)} sections were read."
        if silent:
            read = f"The model wrote nothing for {silent} of {len(sections)} sections."
        return f"Summary of {path.stem}. {read}\n\n{summary}"

    def _combine(
        self, title: str, notes: list[str], focus: str, on_progress: Progress, total: int
    ) -> str:
        while len(groups := book_summary.group_notes(notes)) > 1:
            merged = []
            for group in groups:
                on_progress(total, total)  # nothing new to show, but lets a cancel through
                merged.append(
                    self._note(
                        lambda piece: book_summary.merge_prompt(title, piece, focus),
                        group,
                        book_summary.NOTE_TOKENS,
                    )
                    or group[: book_summary.MAX_NOTE_CHARS]
                )
            notes = merged
        on_progress(total, total)
        summary = self._note(
            lambda piece: book_summary.final_prompt(title, piece, focus),
            groups[0],
            book_summary.SUMMARY_TOKENS,
        )
        return summary or groups[0]

    def _note(self, prompt: Callable[[str], str], text: str, max_tokens: int) -> str:
        """The model's answer about `text`, halving the text while it does not fit."""
        if self._write_text is None:
            raise SkillError("Summaries need a loaded model.")
        try:
            return self._write_text(prompt(text), max_tokens).strip()
        except ContextFullError as error:
            if len(text) <= book_summary.MIN_SECTION_CHARS:
                raise SkillError("The model's context is too small for summaries.") from error
        except (EngineError, httpx.HTTPError) as error:
            raise SkillError(f"The model stopped answering during the summary: {error}") from error
        halves = split_text(text, len(text) // 2 + 1)
        return "\n".join(self._note(prompt, half, max_tokens) for half in halves).strip()
