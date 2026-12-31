"""Cut a long text into numbered parts, so a book can be read a piece at a time.

The same text and size always give the same parts, so "part 37" of a book means the
same passage in a search result and in a later read. Pure functions only.
"""

from __future__ import annotations

from bisect import bisect_right

# How far back from the size limit to look for a line end (or, failing that, a space).
_CUT_WINDOW = 500


def part_starts(text: str, size: int) -> list[int]:
    """Where each part begins. Every part is at most `size` characters long."""
    starts = [0]
    while len(text) - starts[-1] > size:
        starts.append(_cut_before(text, starts[-1] + size, size))
    return starts


def part_text(text: str, starts: list[int], number: int) -> str:
    """The text of part `number`, counting from 1."""
    end = starts[number] if number < len(starts) else len(text)
    return text[starts[number - 1] : end]


def part_at(starts: list[int], offset: int) -> int:
    """The number of the part that holds the character at `offset`, counting from 1."""
    return bisect_right(starts, offset)


def split_text(text: str, size: int) -> list[str]:
    starts = part_starts(text, size)
    return [part_text(text, starts, number) for number in range(1, len(starts) + 1)]


def _cut_before(text: str, limit: int, size: int) -> int:
    window_start = limit - min(_CUT_WINDOW, size // 2)
    for separator in ("\n", " "):
        found = text.rfind(separator, window_start, limit)
        if found != -1:
            return found + 1
    return limit
