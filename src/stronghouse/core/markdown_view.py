"""Lay out a Markdown file for reading in a terminal.

Handles tidy Markdown and books converted from PDF, where code is not marked as code,
comments ("# swap a and b") look like headings and page numbers sit between paragraphs.
A wrong guess only changes how a line looks: its words are always shown.
See docs/adr/0024-markdown-reader.md. Pure functions only.
"""

from __future__ import annotations

import re

from stronghouse.core.markdown_inline import (
    Line,
    Span,
    line_width,
    parse_inline,
    strip_control,
    wrap,
)

TAB_SIZE = 4
CODE_INDENT = "    "
# A shorter source line was probably ended on purpose (code, a verse, an address), so the
# next line is not pulled up to it.
_FULL_LINE_CHARS = 45
_MIN_COLUMN = 5
_MIN_TEXT_WIDTH = 20
_MAX_LIST_INDENT = 12

_HEADING = re.compile(r" {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"\s*(`{3,}|~{3,})([^`]*)$")
_RULE = re.compile(r" {0,3}([-*_])(?:\s*\1){2,}\s*$")
_UNDERLINE = re.compile(r" {0,3}={3,}\s*$")
_BULLET = re.compile(r"(\s*)([-*+•]|\d{1,3}[.)])\s+(\S.*)$")
_QUOTE = re.compile(r" {0,3}>\s?(?!>>)")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_CELL_BREAK = re.compile(r"(?<!\\)\|")
_PAGE_NUMBER = re.compile(r"\s*\d{1,4}\s*$")
# A page's running title: "Stream Ciphers 99" at its foot or "100 Chapter 5" at its top.
_TITLE_WORDS = (
    r"[A-Z][\w'\u2019-]*(?:,? (?:[A-Z][\w'\u2019-]*|a|an|and|for|in|of|on|or|the|to|with))*"
)
_PAGE_FOOT = re.compile(rf"\s*{_TITLE_WORDS} \d{{2,4}}\s*$")
_PAGE_TOP = re.compile(r"\s*\d{1,4} (?:Chapter|Appendix) \w{1,3}\s*$")
_CAPTION = re.compile(r"\s*(?:Figure|Listing|Table) [\dA-Z]+(?:[-.]\d+)?: \S")
_FIGURE = re.compile(r"\s*Figure [\dA-Z]+(?:[-.]\d+)?: \S")
_MIN_FIGURE_LABELS = 3
_CODE = re.compile(
    r"\s*(?:"
    r"(?:\$|>>>|\.\.\.) \S"  # a prompt
    r"|#!|//|/\*"
    r"|[\w.\[\]]+(?:, ?[\w.\[\]]+)* ?(?:[-+*/|&]?=|:=|<-) ?\S"  # assignment
    r"|[\w.]+\(.*\)[;:]?\s*$"  # a call on its own
    r"|(?:def|class|for|while|if|elif|with) .*:\s*$"
    r"|(?:else|try|finally):\s*$"
    r"|(?:import|from) [\w.]+(?: import .*| as \w+)?\s*$"
    r"|(?:print|printf|echo|puts) [\"'$]"
    r"|(?=.*\d)[0-9a-f]{6,}(?: [0-9a-f]{6,})+\s*$"  # a row of hex
    r"|#(?:include|define|ifdef|ifndef|endif)\b"
    r"|.*[{}]\s*$"
    r"|(?:.*[=()\[\]<>].*|\S+(?: \S+){0,2});\s*$"
    r")"
)


def layout(text: str, width: int) -> list[Line]:
    """The lines to show, each a list of styled spans, for a screen `width` columns wide."""
    lines = [strip_control(line.expandtabs(TAB_SIZE)) for line in text.splitlines()]
    return _Layout(lines, max(width, _MIN_TEXT_WIDTH)).run()


def looks_like_code(line: str) -> bool:
    return _CODE.match(line) is not None


class _Layout:
    """Walks the source lines once; each method consumes one kind of block."""

    def __init__(self, lines: list[str], width: int) -> None:
        self.lines = lines
        self.width = width
        self.pos = 0
        self.out: list[Line] = []
        self.in_list = False
        self.first_text = next((i for i, line in enumerate(lines) if line.strip()), 0)

    def run(self) -> list[Line]:
        blocks = (
            self._blank,
            self._fence,
            self._heading,
            self._rule,
            self._table,
            self._quote,
            self._list_item,
            self._indented_code,
        )
        while self.pos < len(self.lines):
            if not any(block() for block in blocks):
                self._paragraph()
        while self.out and not self.out[-1]:
            self.out.pop()
        return self.out

    # ---------- blocks: each returns whether it consumed anything ----------

    def _blank(self) -> bool:
        if self.lines[self.pos].strip():
            return False
        self.pos += 1
        self._gap()
        return True

    def _fence(self) -> bool:
        opening = _FENCE.match(self.lines[self.pos])
        if not opening:
            return False
        end = self._closing_fence(opening.group(1))
        if end is None:  # a stray fence must not turn the rest of a book into code
            self.out.append([Span(self.lines[self.pos], ("dim",))])
            self.pos += 1
            return True
        margin = _indent(self.lines[self.pos])
        for line in self.lines[self.pos + 1 : end]:
            self._code_line(line[min(margin, _indent(line)) :])
        self.pos = end + 1
        return True

    def _heading(self) -> bool:
        line = self.lines[self.pos]
        match = _HEADING.match(line)
        if match and match.group(2):
            if self._is_comment(self.pos):
                self._code_line(line)
                self.pos += 1
                return True
            self._add_heading(match.group(2), len(match.group(1)))
            self.pos += 1
            return True
        if line.strip() and _UNDERLINE.match(self._line(self.pos + 1)):
            self._add_heading(line.strip(), 1)
            self.pos += 2
            return True
        return False

    def _rule(self) -> bool:
        if not _RULE.match(self.lines[self.pos]):
            return False
        self.out.append([Span("─" * self.width, ("dim",))])
        self.pos += 1
        self.in_list = False
        return True

    def _table(self) -> bool:
        divider = self._line(self.pos + 1)
        if "|" not in self.lines[self.pos] or "|" not in divider or not _TABLE_RULE.match(divider):
            return False
        rows = [_cells(self.lines[self.pos])]
        self.pos += 2
        while "|" in self._line(self.pos):
            rows.append(_cells(self.lines[self.pos]))
            self.pos += 1
        self.out += _table_lines(rows, self.width)
        return True

    def _quote(self) -> bool:
        if not _QUOTE.match(self.lines[self.pos]):
            return False
        inner = []
        while _QUOTE.match(self._line(self.pos)):
            inner.append(_QUOTE.sub("", self.lines[self.pos], count=1))
            self.pos += 1
        bar = Span("│ ", ("brass",))
        self.out += [[bar, *line] for line in _Layout(inner, self.width - 2).run()]
        return True

    def _list_item(self) -> bool:
        match = _BULLET.match(self.lines[self.pos])
        if not match or looks_like_code(self.lines[self.pos]):
            return False
        indent, marker, first = match.groups()
        if len(indent) >= len(CODE_INDENT) and not self.in_list:
            return False
        self.pos += 1
        self.in_list = True
        lead = " " * min(len(indent), _MAX_LIST_INDENT)
        shown = "•" if marker in "-*+•" else marker
        if box := re.match(r"\[([ xX])\]\s+", first):
            shown = "☐" if box.group(1) == " " else "☑"
            first = first[box.end() :]
        self._add_text(
            [first, *self._text_lines()],
            [Span(f"{lead}{shown} ", ("brass",))],
            [Span(lead + " " * (len(shown) + 1))],
        )
        return True

    def _indented_code(self) -> bool:
        line = self.lines[self.pos]
        if self.in_list or _indent(line) < len(CODE_INDENT):
            return False
        self._code_line(line[len(CODE_INDENT) :])
        self.pos += 1
        return True

    def _paragraph(self) -> None:
        first = self.lines[self.pos]
        margin = min(_indent(first), _MAX_LIST_INDENT) if self.in_list else 0
        self.in_list = margin > 0
        self.pos += 1
        lead = [Span(" " * margin)] if margin else []
        self._add_text([first, *self._text_lines()], lead, lead)

    # ---------- helpers ----------

    def _line(self, index: int) -> str:
        return self.lines[index] if 0 <= index < len(self.lines) else ""

    def _text_lines(self) -> list[str]:
        """Consume the lines that carry on the current paragraph or list item."""
        start = self.pos
        while self.pos < len(self.lines) and not self._starts_block(self.pos):
            self.pos += 1
        return self.lines[start : self.pos]

    def _starts_block(self, index: int) -> bool:
        line = self.lines[index]
        return (
            not line.strip()
            or (_HEADING.match(line) is not None and not self._is_comment(index))
            or any(p.match(line) for p in (_FENCE, _RULE, _QUOTE, _BULLET))
            or _UNDERLINE.match(self._line(index + 1)) is not None
            or ("|" in line and "|" in (rule := self._line(index + 1)) and _is_table_rule(rule))
        )

    def _closing_fence(self, fence: str) -> int | None:
        closing = re.compile(rf"\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$")
        for index in range(self.pos + 1, len(self.lines)):
            if closing.match(self.lines[index]):
                return index
        return None

    def _is_comment(self, index: int) -> bool:
        """Whether a "# ..." line is more likely a code comment than a chapter name."""
        heading = _HEADING.match(self.lines[index])
        if not heading or len(heading.group(1)) > 1 or index == self.first_text:
            return False
        title = heading.group(2)
        if not title:
            return False
        neighbours = (self._line(index - 1), self._line(index + 1))
        return title[0].islower() or looks_like_code(title) or any(map(looks_like_code, neighbours))

    def _gap(self) -> None:
        if self.out and self.out[-1]:
            self.out.append([])

    def _code_line(self, line: str) -> None:
        self.out.append([Span(CODE_INDENT + line.rstrip(), ("cyan",))] if line.strip() else [])

    def _add_heading(self, title: str, level: int) -> None:
        styles = ("bold", "brass") if level <= 2 else ("bold",)
        self.in_list = False
        self._gap()
        lines = wrap(parse_inline(title, styles), self.width)
        self.out += lines
        if level == 1:
            self.out.append([Span("━" * max(map(line_width, lines)), ("brass",))])
        self.out.append([])

    def _add_text(self, source: list[str], first: Line, rest: Line) -> None:
        """Wrap text lines behind a prefix, keeping code and page numbers on their own lines."""
        prefix = first
        for line, kind in _reflow(source):
            if kind == "code":
                indent = CODE_INDENT if prefix == rest else ""
                shown = [[Span(indent + line, ("cyan",))]]
            elif kind == "aside":
                shown = [[Span(line.strip(), ("dim",))]]
            else:
                room = max(self.width - line_width(rest), _MIN_TEXT_WIDTH)
                shown = wrap(parse_inline(line), room)
            for spans in shown:
                self.out.append([*prefix, *spans])
                prefix = rest


def _reflow(source: list[str]) -> list[tuple[str, str]]:
    """Join lines that were only broken to fit a page. Returns (text, kind) pairs, where
    kind is "text", "code" or "aside" (page numbers and titles, words out of a figure)."""
    joined: list[tuple[str, str]] = []
    can_join = False
    labels = _figure_labels(source)
    for index, line in enumerate(source):
        if index in labels or _is_page_mark(source, index):
            joined.append((line, "aside"))
            can_join = False
        elif looks_like_code(line) or _is_inside_code(source, index, joined):
            joined.append((line.rstrip(), "code"))
            can_join = False
        else:
            text = line.strip()
            if can_join and not _starts_apart(source, index):
                before = joined[-1][0]
                hyphenated = before[-2:-1].isalpha() and before[-1] == "-" and text[0].islower()
                joined[-1] = (before + ("" if hyphenated else " ") + text, "text")
            else:
                joined.append((text, "text"))
            can_join = len(text) >= _FULL_LINE_CHARS and not line.endswith("  ")
    return joined


def _is_page_mark(source: list[str], index: int) -> bool:
    """A page number, or the title printed with it on the first or last line of a page."""
    line = source[index]
    return (
        _PAGE_NUMBER.match(line) is not None
        or (index == 0 and _PAGE_TOP.match(line) is not None)
        or (index == len(source) - 1 > 0 and _PAGE_FOOT.match(line) is not None)
    )


def _figure_labels(source: list[str]) -> set[int]:
    """Lines just above a figure's caption that are words out of the drawing."""
    labels: set[int] = set()
    for index, line in enumerate(source):
        if not _FIGURE.match(line):
            continue
        start = index
        while start > 0 and _may_be_label(source[start - 1]):
            start -= 1
        if index - start >= _MIN_FIGURE_LABELS:
            labels.update(range(start, index))
    return labels


def _may_be_label(line: str) -> bool:
    text = line.strip()
    return (
        len(text) < _FULL_LINE_CHARS
        and not text.endswith((".", ":", ";", ","))
        and not _CAPTION.match(text)
        and not looks_like_code(text)
    )


def _starts_apart(source: list[str], index: int) -> bool:
    """Whether a line is a caption, or a new sentence right after one."""
    if _CAPTION.match(source[index]):
        return True
    return _CAPTION.match(source[index - 1]) is not None and source[index].lstrip()[0].isupper()


def _is_inside_code(source: list[str], index: int, before: list[tuple[str, str]]) -> bool:
    """Whether the lines around this one make it code, though it does not look like it."""
    line = source[index]
    if line.lstrip().startswith("# "):  # a real heading would have ended the paragraph
        return True
    if not before or before[-1][1] != "code":
        return False
    return line.startswith(" ") or (index + 1 < len(source) and looks_like_code(source[index + 1]))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_table_rule(line: str) -> bool:
    return _TABLE_RULE.match(line) is not None


def _cells(line: str) -> list[str]:
    inner = line.strip().removeprefix("|")
    if inner.endswith("|") and not inner.endswith("\\|"):
        inner = inner[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _CELL_BREAK.split(inner)]


def _table_lines(rows: list[list[str]], width: int) -> list[Line]:
    columns = max(map(len, rows))
    if columns * (_MIN_COLUMN + 3) > width:  # no room for columns: one line per row
        return [line for row in rows for line in wrap(parse_inline(" | ".join(row)), width)]
    cells = [
        [parse_inline(cell, ("bold",) if index == 0 else ()) for cell in row]
        + [[] for _ in range(columns - len(row))]
        for index, row in enumerate(rows)
    ]
    natural = [max(_MIN_COLUMN, *(line_width(row[c]) for row in cells)) for c in range(columns)]
    widths = _fit(natural, width - 3 * (columns - 1))
    lines: list[Line] = []
    for index, row in enumerate(cells):
        wrapped = [
            wrap(cell, size, break_words=True) for cell, size in zip(row, widths, strict=True)
        ]
        for level in range(max(map(len, wrapped))):
            line: Line = []
            for column, cell in enumerate(wrapped):
                part = cell[level] if level < len(cell) else []
                line += [Span(" │ ", ("dim",))] if column else []
                line += [*part, Span(" " * (widths[column] - line_width(part)))]
            lines.append(line)
        if index == 0:
            lines.append([Span("─┼─".join("─" * size for size in widths), ("dim",))])
    return lines


def _fit(natural: list[int], room: int) -> list[int]:
    """Narrow the widest columns until the table fits, leaving short ones alone."""
    limit = max(natural)
    while sum(min(size, limit) for size in natural) > room and limit > _MIN_COLUMN:
        limit -= 1
    return [min(size, limit) for size in natural]
