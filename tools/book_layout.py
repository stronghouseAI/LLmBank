"""Rebuild Markdown from the positioned text of a PDF book.

A PDF only says which characters sit where, in which font and size. That is enough to
tell a power (small and raised) from a digit, code (fixed-width font) from prose, and a
running page title from text. Pure functions: convert_book.py reads and writes the files.
See docs/adr/0025-convert-books-again.md.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median

_SMALL = 0.85  # a power or index is at most this much of the size of its line
_SHIFT = 0.1  # and sits at least this much (of that size) above or below the line
_HEADING = 1.12  # a heading is at least this much larger than the text of the book
_CHAPTER, _SECTION = 1.8, 1.3
_WORD_GAP = 0.18  # a wider gap between two pieces, in text sizes, is a space
_INDENT = 0.8  # a line starting this many text sizes further right is a new paragraph
_MAX_RUNNING_TITLE = 90
_LABEL_WORDS = 7  # a line with more words than this is a sentence, not part of a drawing
_BULLETS = "•▪■●◦‣∙"
_CAPTION = re.compile(r"(?:Figure|Fig\.) [\dA-Z]+(?:[-.]\d+)?\b")
_ORDINAL = re.compile(r"(?:st|nd|rd|th)$")
_NUMBERED = re.compile(r"\d{1,2}[.)] ")
_LAST_WORD = re.compile(r"([A-Za-z]+)-$")
_FIRST_WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Piece:
    """Text in one font: where it starts and ends, and the height of its baseline."""

    text: str
    size: float
    x0: float
    x1: float
    base: float  # grows downwards, as in the PDF reader
    font: str = ""
    mono: bool = False
    bold: bool = False


@dataclass
class Row:
    """One printed line."""

    page: int
    pieces: list[Piece]
    indent: float = 0.0  # from the left edge of the page's text
    kind: str = "text"  # text, code, heading, figure or dropped

    @property
    def main(self) -> Piece:
        """The piece that sets the size and baseline: the longest of the large ones."""
        solid = [p for p in self.pieces if p.text.strip()] or self.pieces
        largest = max(p.size for p in solid)
        return max((p for p in solid if p.size > largest * _SMALL), key=lambda p: len(p.text))

    @property
    def raw(self) -> str:
        return "".join(p.text for p in self.pieces).strip()


@dataclass
class Book:
    markdown: str
    powers: list[str] = field(default_factory=list)  # a few words around each raised number
    page_titles: int = 0
    figures: int = 0


def rebuild(pages: Iterable[list[list[Piece]]]) -> Book:
    """Markdown for a book, given each page as lines of pieces in reading order."""
    rows = [
        Row(number, pieces)
        for number, lines in enumerate(pages)
        for pieces in join_lines([line for line in lines if any(p.text.strip() for p in line)])
    ]
    if not rows:
        return Book("")
    size, font = _body_style(rows)
    _set_indents(rows, size)
    by_page: dict[int, list[Row]] = {}
    for row in rows:
        by_page.setdefault(row.page, []).append(row)
    titles = _drop_running_titles(list(by_page.values()), size)
    for row in rows:
        if row.kind == "text":
            row.kind = _kind(row, size)
    figures = sum(_mark_figure_words(page, size, font) for page in by_page.values())
    writer = _Writer(size, _leading(rows), _vocabulary(rows))
    for row in rows:
        writer.add(row)
    return Book(writer.finish(), find_powers(rows), titles, figures)


def join_lines(lines: list[list[Piece]]) -> list[list[Piece]]:
    """Put pieces of one printed line back together: readers often split off the powers."""
    joined: list[list[Piece]] = []
    for line in lines:
        if joined and _same_line(joined[-1], line):
            joined[-1] += line
        else:
            joined.append(list(line))
    return joined


def _same_line(before: list[Piece], after: list[Piece]) -> bool:
    left, right = Row(0, before).main, Row(0, after).main
    larger = max(left.size, right.size)
    if larger > 2 * min(left.size, right.size):  # a large first letter, not a power
        return False
    gap = after[0].x0 - before[-1].x1
    near = abs(left.base - right.base) < larger * (0.1 if left.size == right.size else 0.6)
    return near and -0.3 * larger < gap < 3 * larger


# ---------- one line of text ----------


def line_text(row: Row) -> str:
    """The line as Markdown: 2^256, x_1 and `code`."""
    main = row.main
    groups: list[tuple[str, str]] = []
    end: float | None = None
    for piece in row.pieces:
        style = _style(piece, main)
        text = piece.text
        spaced = not groups or groups[-1][1][-1:].isspace() or text[:1].isspace()
        if end is not None and not spaced and piece.x0 - end > _WORD_GAP * main.size:
            text = " " + text
        end = piece.x1
        if text.isspace():  # a space belongs to the plain text, whatever its height
            style = groups[-1][0] if groups and groups[-1][0] == "`" and piece.mono else ""
        if groups and groups[-1][0] == style:
            groups[-1] = (style, groups[-1][1] + text)
        elif text:
            groups.append((style, text))
    out = ""
    for index, (style, text) in enumerate(groups):
        following = groups[index + 1][1] if index + 1 < len(groups) else ""
        out += _styled(style, text, out, following)
    return re.sub(r"\s+", " ", out).strip()


def _style(piece: Piece, main: Piece) -> str:
    if piece.size <= main.size * _SMALL:
        lift = (main.base - piece.base) / main.size
        if lift > _SHIFT:
            return "^"
        if lift < -_SHIFT:
            return "_"
    return "`" if piece.mono else ""


def _styled(style: str, text: str, before: str, following: str) -> str:
    inner = text.strip()
    if not style or not inner:
        return text
    if not before.strip() and style == "^":  # a footnote's own number
        return f"{inner} "
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()) :]
    if style == "`":
        return text if "`" in inner else f"{lead}`{inner}`{trail}"
    if (
        before[-1:].isspace()  # the top of a fraction, not a power
        or not any(char.isalnum() for char in inner)
        or (style == "^" and _ORDINAL.match(inner))
    ):
        return text
    simple = inner.isalnum() and not (not trail and following[:1].isalnum())
    return f"{lead}{style}{inner if simple else f'({inner})'}{trail}"


def code_text(row: Row) -> str:
    """A line of code, with the gaps between its pieces kept as spaces."""
    out, end = "", None
    width = _char_width(row)
    for piece in row.pieces:
        if end is not None and width:
            out += " " * round((piece.x0 - end) / width)
        out += piece.text
        end = piece.x1
    return out.rstrip()


def _char_width(row: Row) -> float:
    longest = max(row.pieces, key=lambda p: (p.mono, len(p.text)))
    return (longest.x1 - longest.x0) / max(len(longest.text), 1)


def find_powers(rows: list[Row]) -> list[str]:
    """Where a number was raised to a power, with a few words around it, to check by eye."""
    found = []
    for row in rows:
        if row.kind in ("text", "heading"):
            text = line_text(row)
            found += [
                text[max(0, match.start() - 30) : match.end() + 20].strip()
                for match in re.finditer(r"\d\^(?:\d+|\([^)]*\))", text)
            ]
    return found


# ---------- what each line is ----------


def _body_style(rows: list[Row]) -> tuple[float, str]:
    """The size and font most of the prose is set in."""
    counts: Counter[tuple[float, str]] = Counter()
    for row in rows:
        for piece in row.pieces:
            if not piece.mono:
                counts[round(piece.size, 1), piece.font] += len(piece.text)
    if not counts:
        return rows[0].main.size, ""
    return counts.most_common(1)[0][0]


def _set_indents(rows: list[Row], size: float) -> None:
    """Measure from each page's own text edge: left and right pages differ in print."""
    edges: dict[int, Counter[int]] = {}
    for row in rows:
        if not row.main.mono and abs(row.main.size - size) < 0.6:
            edges.setdefault(row.page, Counter())[round(row.pieces[0].x0)] += 1
    usual = [count.most_common(1)[0][0] for count in edges.values()]
    fallback = median(usual) if usual else 0
    for row in rows:
        count = edges.get(row.page)
        edge = count.most_common(1)[0][0] if count else fallback
        row.indent = row.pieces[0].x0 - edge


def _drop_running_titles(pages: list[list[Row]], size: float) -> int:
    """Drop page numbers and titles that stand apart at the top or bottom of pages."""
    candidates = [row for page in pages for row in _outer_rows(page, size)]
    seen = Counter(_without_numbers(row) for row in candidates)
    dropped = 0
    for row in candidates:
        words = _without_numbers(row)
        if not words or (seen[words] > 1 and words != row.raw) or seen[words] > 2:
            row.kind = "dropped"
            dropped += 1
    return dropped


def _outer_rows(page: list[Row], size: float) -> list[Row]:
    rows = sorted(page, key=lambda row: row.main.base)
    if len(rows) < 2:
        return []
    found = []
    for ordered in (rows, rows[::-1]):
        edge = ordered[0].main.base  # a title and its page number may be separate rows
        outer = [row for row in ordered if abs(row.main.base - edge) < 0.3 * size]
        inner = ordered[len(outer) : len(outer) + 1]
        if inner and abs(inner[0].main.base - edge) > 1.5 * size:
            found += [r for r in outer if not r.main.mono and len(r.raw) <= _MAX_RUNNING_TITLE]
    return found


def _without_numbers(row: Row) -> str:
    return re.sub(r"^\d+\s*|\s*\d+$", "", row.raw)


def _kind(row: Row, size: float) -> str:
    solid = [p for p in row.pieces if p.text.strip()]
    letters = sum(len(p.text.strip()) for p in solid)
    if sum(len(p.text.strip()) for p in solid if p.mono) >= 0.8 * letters:
        return "code"
    if row.main.size >= size * _HEADING:
        return "heading"
    return "text"


def _mark_figure_words(page: list[Row], size: float, font: str) -> int:
    """Mark the words inside drawings: the short lines between a figure's caption and the
    last line above it that is a sentence, code, a heading or set like normal text."""
    figures = 0
    rows = sorted((row for row in page if row.kind != "dropped"), key=lambda r: r.main.base)
    for index, row in enumerate(rows):
        if row.kind != "text" or not _CAPTION.match(row.raw):
            continue
        figures += 1
        for above in reversed(rows[:index]):
            like_text = above.main.font == font and abs(above.main.size - size) < 0.6
            sentence = len(above.raw.split()) > _LABEL_WORDS
            if above.kind != "text" or like_text or sentence or _CAPTION.match(above.raw):
                break
            above.kind = "figure"
    return figures


def _leading(rows: list[Row]) -> float:
    """The usual distance from one line of prose to the next."""
    steps = [
        below.main.base - above.main.base
        for above, below in pairwise(rows)
        if above.page == below.page and above.kind == below.kind == "text"
    ]
    steps = [step for step in steps if step > 0]
    return median(steps) if steps else 0.0


def _vocabulary(rows: list[Row]) -> set[str]:
    """Whole words of the book, to tell "encryp-tion" from "misuse-resistant"."""
    words: set[str] = set()
    for row in rows:
        if row.kind == "text":
            words.update(re.findall(r"[a-z]+(?:-[a-z]+)*(?![a-z-])", row.raw.lower()))
    return words


# ---------- writing ----------


class _Writer:
    """Collects lines into paragraphs, headings and blocks of code."""

    def __init__(self, size: float, leading: float, words: set[str]) -> None:
        self.size = size
        self.leading = leading
        self.words = words
        self.blocks: list[str] = []
        self.text = ""
        self.code: list[Row] = []
        self.last: Row | None = None  # the last line of the paragraph or heading
        self.in_item = False
        self.first_letter = ""  # a chapter's large first letter, waiting for its word
        self.figure: list[str] = []

    def add(self, row: Row) -> None:
        if row.kind == "dropped":
            return
        if row.kind == "figure":
            self.figure.append(line_text(row))
            return
        if row.kind == "code":
            self._end_text()
            self.code.append(row)
            return
        if self.code:
            self._end_code()
        if row.kind == "heading":
            self._add_heading(row)
        else:
            self._add_text(row)

    def finish(self) -> str:
        self._end_code()
        self._end_text()
        self._end_figure()
        return "\n\n".join(self.blocks) + "\n"

    def _add_heading(self, row: Row) -> None:
        text = line_text(row)
        if len(text) == 1 and text.isalpha():
            self._end_text()
            self.first_letter = text
            return
        last = self.last
        if last and last.kind == "heading" and last.page == row.page:
            step = abs(row.main.base - last.main.base)
            if abs(last.main.size - row.main.size) < 0.6 and step < 1.6 * row.main.size:
                self.text += " " + text
                self.last = row
                return
        self._end_text()
        ratio = row.main.size / self.size
        level = 1 if ratio >= _CHAPTER else 2 if ratio >= _SECTION else 3
        self.text = "#" * level + " " + text
        self.last = row

    def _add_text(self, row: Row) -> None:
        text = line_text(row)
        if text[:1] in _BULLETS and text:
            self._end_text()
            self.text = "- " + text[1:].strip()
            self.in_item = True
        elif self.text and not self._starts_paragraph(row, text):
            self.text = self._joined(self.text, text)
        else:
            self._end_text()
            self.text = self.first_letter + (f"\\{text}" if text.startswith("#") else text)
            self.first_letter = ""
            self.in_item = _NUMBERED.match(text) is not None
        self.last = row

    def _starts_paragraph(self, row: Row, text: str) -> bool:
        last = self.last
        if last is None or last.kind != "text" or _CAPTION.match(text) or _CAPTION.match(last.raw):
            return True
        if _NUMBERED.match(text) and last.raw.endswith((".", ":", "?", "!")):
            return True
        if row.page == last.page:
            step = row.main.base - last.main.base
            if step < 0 or step > 1.4 * self.leading:
                return True
        shift = (row.indent - last.indent) / self.size
        if self.in_item:  # the lines of a list item hang to the right of its mark
            return shift > 3 or shift < -_INDENT
        return shift > _INDENT

    def _joined(self, before: str, after: str) -> str:
        if before.endswith("\u00ad"):
            return before[:-1] + after
        head, tail = _LAST_WORD.search(before), _FIRST_WORD.match(after)
        if not head or not tail:
            return f"{before} {after}"
        first, rest = head.group(1).lower(), tail.group()
        if f"{first}-{rest}" in self.words and first + rest not in self.words:
            return before + after
        return before[:-1] + after

    def _end_text(self) -> None:
        if self.text:
            self.blocks.append(self.text)
            if _CAPTION.match(self.text):
                self._end_figure()
        self.text = ""
        self.last = None
        self.in_item = False

    def _end_figure(self) -> None:
        if self.figure:
            self.blocks.append(f"*[Words in the figure: {' · '.join(self.figure)}]*")
        self.figure = []

    def _end_code(self) -> None:
        if not self.code:
            return
        left = min(row.indent for row in self.code)
        lines = []
        for above, row in zip([None, *self.code], self.code, strict=False):
            if above and above.page == row.page:
                step = row.main.base - above.main.base
                lines += [""] if step > 1.8 * row.main.size else []
            width = _char_width(row)
            lines.append(
                " " * (round((row.indent - left) / width) if width else 0) + code_text(row)
            )
        fence = "````" if any("```" in line for line in lines) else "```"
        self.blocks.append("\n".join([fence, *lines, fence]))
        self.code = []
