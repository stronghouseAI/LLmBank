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
from stronghouse.core.book_points import Point, notes_for_question
from stronghouse.core.passages import WINDOW_CHARS, Passage, PassageRanker, passage_from
from stronghouse.core.text_parts import part_at, part_starts, split_text
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.engine import ContextFullError, EngineError
from stronghouse.services.skills.common import SkillError, resolve_path
from stronghouse.services.skills.files import READ_PART_CHARS
from stronghouse.services.skills.text_files import existing_file, read_text, walk_files

MAX_PASSAGES = 5
MAX_NOTES = 3  # out-of-date notes per search, so they fit beside the passages
BOOK_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".rst", ".org", ".adoc"}

# Called with (sections read, sections in total); may raise to stop the summary.
Progress = Callable[[int, int], None]
# Gives what the book check found out of date in a book, by title (docs/adr/0025-book-check.md).
PointLookup = Callable[[str], list[Point]]


class TextWriter(Protocol):
    def __call__(self, prompt: str, max_tokens: int) -> str: ...


def find_passages(
    args: dict,
    book_points: PointLookup = lambda _title: [],
    converted: ConvertedBooks | None = None,
) -> str:
    query = str(args["query"])
    ranker = PassageRanker(query)
    if not ranker.terms:
        raise SkillError("The question has no words to search for. Use the topic's key words.")
    converted = converted or ConvertedBooks()
    books, pdfs = _books_in(resolve_path(args["folder"]), converted)
    unreadable = 0
    for path in books:
        try:
            ranker.add(str(path), path.stem, read_text(path))
        except (OSError, SkillError):
            unreadable += 1
    searched = _searched_line(len(books) - unreadable, unreadable, pdfs)
    if newer := sum(converted.holds(path) for path in books):
        searched += f" {newer} of them newly converted from PDF."
    best = ranker.best(MAX_PASSAGES)
    if not best:
        return f"No passages match. {searched} Try other words for the same thing."
    titles_seen: set[str] = set()
    notes_left = MAX_NOTES
    lines = [f"Best matches for: {query}. {searched}"]
    for number, ranked in enumerate(best, start=1):
        text = read_text(Path(ranked.source))
        starts = part_starts(text, READ_PART_CHARS)
        passage = passage_from(text, ranked)
        part = part_at(starts, passage.offset + WINDOW_CHARS // 2)
        lines.append(_format(number, passage, part, len(starts)))
        title = Path(ranked.source).stem
        if title not in titles_seen:
            titles_seen.add(title)
            notes = notes_for_question(book_points(title), query)[:notes_left]
            notes_left -= len(notes)
            lines += notes
    lines.append(
        "In your answer, name the book and part each fact came from. "
        "If these passages do not answer the question, say so."
    )
    if notes_left < MAX_NOTES:
        lines.append(
            "Where an OUT OF DATE note affects your answer, say what the book says, what has "
            "changed, and give the note's source link."
        )
    return "\n\n".join(lines)


def _books_in(target: Path, converted: ConvertedBooks) -> tuple[list[Path], int]:
    """The books to search, and how many PDFs were passed over."""
    if not target.is_dir():
        return [existing_file(target)], 0
    files = list(walk_files(target))
    books = converted.prefer(path for path in files if path.suffix.lower() in BOOK_SUFFIXES)
    return books, sum(path.suffix.lower() == ".pdf" for path in files)


def _searched_line(searched: int, unreadable: int, pdfs: int) -> str:
    line = f"Searched {searched} text file{'' if searched == 1 else 's'}."
    if unreadable:
        line += f" {unreadable} could not be read."
    if pdfs:
        line += f" Skipped {pdfs} PDFs, which this cannot search."
    return line


def _format(number: int, passage: Passage, part: int, parts: int) -> str:
    return (
        f"[{number}] {Path(passage.source).stem}, part {part} of {parts}\n"
        f"File: {passage.source}\n{passage.text}"
    )


class BookSummarizer:
    """Reads a whole text section by section with the loaded model."""

    def __init__(
        self, write_text: TextWriter | None, book_points: PointLookup = lambda _title: []
    ) -> None:
        self._write_text = write_text
        self._book_points = book_points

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
        notes_lines = notes_for_question(self._book_points(path.stem), focus)
        return "\n\n".join([f"Summary of {path.stem}. {read}", summary, *notes_lines])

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
