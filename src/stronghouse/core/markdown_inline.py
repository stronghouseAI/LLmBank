"""Turn one stretch of Markdown text into styled spans, and wrap spans to a width.

Spans carry style names, not colour codes, so measuring and wrapping stay simple and the
terminal client alone decides how a style looks. Pure functions only.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from html import unescape
from itertools import groupby


@dataclass(frozen=True)
class Span:
    text: str
    styles: tuple[str, ...] = ()


Line = list[Span]

# Lengths are capped so a stray symbol in a huge line cannot make matching slow.
# Underscores only count as emphasis around several words: these books are full of names
# such as __init__ that must keep theirs.
_INLINE = re.compile(
    r"(?<!`)(?P<ticks>`{1,9})(?!`)(?P<code>.{1,500}?)(?<!`)(?P=ticks)(?!`)"
    r"|\\(?P<escaped>[\\`*_#\[\]])"
    r"|!\[(?P<alt>[^\]\n]{0,500})\]\([^)\s]*(?:\s+\"[^\"]*\")?\)"
    r"|(?<!\\)\[(?P<label>[^\[\]\n]{1,500})\]\((?P<url>[^)\s]*)(?:\s+\"[^\"]*\")?\)"
    r"|(?<![\w*])\*\*(?=\S)(?P<bold>.{1,500}?)(?<=\S)\*\*(?!\*)"
    r"|(?<![\w*])\*(?=[^\s*])(?P<italic>[^*]{1,500}?)(?<=\S)\*(?![\w*])"
    r"|(?<!\w)__(?=\S)(?P<ubold>[^_\s]{1,80}\s[^_]{1,500})(?<=\S)__(?!\w)"
    r"|(?<!\w)_(?=\S)(?P<uitalic>[^_\s]{1,80}\s[^_]{1,500})(?<=\S)_(?!\w)"
    r"|(?P<entity>&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z]\w{1,30});)"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_control(text: str) -> str:
    """Drop control characters, so a file cannot send commands to the terminal."""
    return _CONTROL.sub("", text)


def parse_inline(text: str, styles: tuple[str, ...] = ()) -> Line:
    """Style bold, italics, code, links and images; everything else stays as written."""
    spans: Line = []
    end = 0
    for match in _INLINE.finditer(text):
        if match.start() > end:
            spans.append(Span(text[end : match.start()], styles))
        spans += _styled(match, styles)
        end = match.end()
    if end < len(text):
        spans.append(Span(text[end:], styles))
    return spans


def _styled(match: re.Match[str], styles: tuple[str, ...]) -> Line:
    found = match.groupdict()
    if found["code"] is not None:
        return [Span(found["code"], (*styles, "cyan"))]
    if found["escaped"] is not None:
        return [Span(found["escaped"], styles)]
    if found["alt"] is not None:
        return [Span(f"[image: {found['alt']}]" if found["alt"] else "[image]", ("dim",))]
    if found["label"] is not None:
        return _link(found["label"], found["url"], styles)
    if found["entity"] is not None:
        return [Span(strip_control(unescape(found["entity"])), styles)]
    bold = found["bold"] or found["ubold"]
    if bold is not None:
        return parse_inline(bold, (*styles, "bold"))
    return parse_inline(found["italic"] or found["uitalic"], (*styles, "italic"))


def _link(label: str, url: str, styles: tuple[str, ...]) -> Line:
    spans = parse_inline(label, (*styles, "underline"))
    if url.startswith(("http://", "https://")) and url != label:
        spans.append(Span(f" ({url})", ("dim",)))
    return spans


def text_width(text: str) -> int:
    """Terminal columns `text` takes: wide characters take two, combining marks none."""
    if text.isascii():
        return len(text)
    return sum(
        0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in "WF" else 1
        for char in text
    )


def line_width(line: Line) -> int:
    return sum(text_width(span.text) for span in line)


def wrap(spans: Line, width: int, break_words: bool = False) -> list[Line]:
    """Fill lines of at most `width` columns. A longer word gets a line of its own,
    or is cut into pieces with `break_words`."""
    lines: list[Line] = [[]]
    used = 0
    for word in _words(spans):
        size = line_width(word)
        if used and used + 1 + size > width:
            lines.append([])
            used = 0
        if break_words and size > width:
            pieces = _cut(word, width)
            lines[-1:] = pieces
            used = line_width(pieces[-1])
            continue
        if used:
            same = lines[-1][-1].styles == word[0].styles
            lines[-1].append(Span(" ", word[0].styles if same else ()))
            used += 1
        lines[-1] += word
        used += size
    return [_merged(line) for line in lines]


def _merged(line: Line) -> Line:
    """Join neighbours of the same style, so a phrase is one span."""
    return [
        Span("".join(span.text for span in group), styles)
        for styles, group in groupby(line, key=lambda span: span.styles)
    ]


def _words(spans: Line) -> list[Line]:
    """Words, each possibly made of several spans: `**Note**:` is one word."""
    words: list[Line] = []
    joined = False  # whether the next piece continues the last word
    for span in spans:
        for piece in re.split(r"(\s+)", span.text):
            if not piece:
                continue
            if piece.isspace():
                joined = False
                continue
            if joined:
                words[-1].append(Span(piece, span.styles))
            else:
                words.append([Span(piece, span.styles)])
            joined = True
    return words


def _cut(word: Line, width: int) -> list[Line]:
    lines: list[Line] = [[]]
    used = 0
    for span in word:
        for char in span.text:
            size = text_width(char)
            if used and used + size > width:
                lines.append([])
                used = 0
            lines[-1].append(Span(char, span.styles))
            used += size
    return lines
