"""Notice a reply that is stuck writing the same block over and over. Pure text rules.

Only exact, back-to-back copies count, and only many of them, because code, tables and
lists repeat a little by nature. See docs/adr/0028-stop-looping-replies.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LONG_UNIT = 200  # characters; a repeated block this long is a paragraph, not a table row
LONG_UNIT_COPIES = 4
LONG_UNIT_SPAN = 2000
SHORT_UNIT_SPAN = 6000  # short units (rows, zeros, dashes) repeat legitimately for longer
MAX_UNIT = 3000
CHECK_EVERY = 256  # new characters between checks
_PROBE = 64


@dataclass
class RepetitionWatch:
    """Feed it a reply as it streams. `add` returns how many characters at the end are
    surplus copies once the reply is stuck, and None while it is fine."""

    _text: str = ""
    _unchecked: int = field(default=0)

    def add(self, piece: str) -> int | None:
        self._text += piece
        self._unchecked += len(piece)
        if self._unchecked < CHECK_EVERY:
            return None
        self._unchecked = 0
        return surplus_copies(self._text)


def surplus_copies(text: str) -> int | None:
    """Characters to cut so one copy of the repeated block stays; None if not stuck."""
    unit = _stuck_unit(text)
    if unit is None:
        return None
    start = len(text) - unit
    while start > 0 and text[start - 1] == text[start - 1 + unit]:
        start -= 1
    cut = start + unit
    line_end = text.find("\n", cut, cut + unit)
    if line_end >= 0:  # finish the line, rather than stop in the middle of a word
        cut = line_end
    return len(text) - cut


def _stuck_unit(text: str) -> int | None:
    """Length of the block the text ends in too many copies of."""
    if len(text) <= _PROBE:
        return None
    probe = text[-_PROBE:]
    smaller: list[int] = []
    end = len(text) - 1
    while (found := text.rfind(probe, 0, end)) >= 0:
        unit = len(text) - _PROBE - found
        if unit > MAX_UNIT:
            return None
        span = _span_needed(unit)
        # Seventeen copies of a short row also look like copies of a long block, so a
        # long block only counts when no smaller unit explains the same text.
        if _repeats(text, unit, span) and not any(_repeats(text, s, span) for s in smaller):
            return unit
        if unit < LONG_UNIT:
            smaller.append(unit)
        end = found + _PROBE - 1
    return None


def _span_needed(unit: int) -> int:
    if unit < LONG_UNIT:
        return SHORT_UNIT_SPAN
    return max(unit * LONG_UNIT_COPIES, LONG_UNIT_SPAN)


def _repeats(text: str, unit: int, span: int) -> bool:
    """Whether the last `span` characters are back-to-back copies of one `unit`."""
    if span > len(text):
        return False
    tail = text[-span:]
    return tail[unit:] == tail[:-unit]
