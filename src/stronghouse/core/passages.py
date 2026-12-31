"""Find the passages of a book collection that best match a question.

Plain word matching, no index and no embedding model: each text is viewed as fixed
windows, and a window scores higher for rarer words and for more of the question's
words. Pure functions only. See docs/adr/0023-reading-books.md.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

WINDOW_CHARS = 800
MAX_PER_SOURCE = 2  # one book must not fill the whole answer
_CONTEXT_CHARS = 100  # shown on each side of a window, so sentences are not cut short
_CANDIDATES = 60
_WHOLE_WORD_MAX = 3  # "c", "go" and "ssh" must match as whole words, not as beginnings
_TITLE_WEIGHT = 0.5
_PHRASE_BONUS = 1.5
_LISTING_PENALTY = 0.3
_LISTING_DIGIT_SHARE = 0.08

_WORD = re.compile(r"\w[\w+#]*")
_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^#{1,6}\s+(\S.*)$")
_STOPWORDS = frozenset(
    "a about all also an and any are as at be been book books but by can could did do does "  # noqa: SIM905
    "explain find for from get had has have how i if in into is it its me mean my of on or "
    "our say says should show so tell than that the their them then there these they this "
    "to use used using was we were what when where which who why will with would you your".split()
)


@dataclass(frozen=True)
class Passage:
    source: str  # the path the text came from
    offset: int  # where the matching window starts in the text
    text: str
    heading: str  # the closest heading above it, or ""


@dataclass
class _Source:
    name: str
    title_terms: set[str]
    windows: dict[int, Counter[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedWindow:
    source: str
    window: int


def query_terms(query: str) -> list[str]:
    """The words of a question worth searching for, lower case and without endings."""
    words = [word for word in _WORD.findall(query.lower()) if word not in _STOPWORDS]
    return list(dict.fromkeys(_stem(word) for word in words))


class PassageRanker:
    """Feed it one text at a time, so a large collection is never all in memory."""

    def __init__(self, query: str) -> None:
        self.terms = query_terms(query)
        self._phrase = " ".join(query.lower().split())
        self._sources: list[_Source] = []
        self._window_count = 0
        self._phrase_windows: set[tuple[str, int]] = set()
        self._listings: set[tuple[str, int]] = set()

    def add(self, source: str, title: str, text: str) -> None:
        lowered = _lower_same_length(text)
        title_lowered = title.lower()
        entry = _Source(source, {t for t in self.terms if _positions(title_lowered, t)})
        for term in self.terms:
            for position in _positions(lowered, term):
                entry.windows.setdefault(position // WINDOW_CHARS, Counter())[term] += 1
        if entry.title_terms and text.strip():
            entry.windows.setdefault(0, Counter())  # a title match alone still finds the book
        self._window_count += len(text) // WINDOW_CHARS + 1
        self._sources.append(entry)
        if len(self.terms) > 1:
            for position in _find_all(lowered, self._phrase):
                self._phrase_windows.add((source, position // WINDOW_CHARS))
        for window in entry.windows:
            start = window * WINDOW_CHARS
            if _is_listing(text[start : start + WINDOW_CHARS]):
                self._listings.add((source, window))

    def best(self, limit: int) -> list[RankedWindow]:
        """The best windows, best first, with at most MAX_PER_SOURCE from one text."""
        weights = self._term_weights()
        scored = (
            (self._score(source, window, counts, weights), RankedWindow(source.name, window))
            for source in self._sources
            for window, counts in source.windows.items()
        )
        candidates = heapq.nlargest(_CANDIDATES, scored, key=lambda item: item[0])
        per_source = limit if len(self._sources) == 1 else MAX_PER_SOURCE
        return _capped((ranked for _, ranked in candidates), limit, per_source)

    def _term_weights(self) -> dict[str, float]:
        seen_in: Counter[str] = Counter()
        for source in self._sources:
            for counts in source.windows.values():
                seen_in.update(counts.keys())
        return {t: math.log(1 + self._window_count / (1 + seen_in[t])) for t in self.terms}

    def _score(
        self, source: _Source, window: int, counts: Counter[str], weights: dict[str, float]
    ) -> float:
        score = sum(weights[term] * 2 * n / (n + 1) for term, n in counts.items())
        score += sum(_TITLE_WEIGHT * weights[term] for term in source.title_terms)
        if (source.name, window) in self._phrase_windows:
            score *= _PHRASE_BONUS
        if (source.name, window) in self._listings:
            score *= _LISTING_PENALTY
        return score


def passage_from(text: str, ranked: RankedWindow) -> Passage:
    """The readable passage for a ranked window, widened to whole words."""
    offset = ranked.window * WINDOW_CHARS
    start = max(0, offset - _CONTEXT_CHARS)
    end = min(len(text), offset + WINDOW_CHARS + _CONTEXT_CHARS)
    if start:
        start = _next_space(text, start, offset)
    if end < len(text):
        end = max(text.rfind(" ", offset, end), text.rfind("\n", offset, end), offset + 1)
    shown = " ".join(text[start:end].split())
    return Passage(ranked.source, min(offset, len(text)), shown, heading_before(text, offset))


def heading_before(text: str, offset: int) -> str:
    """The last Markdown heading at or above `offset`, ignoring code blocks.

    Without the code block check, a shell comment such as "# install it" would be
    reported as the name of a chapter.
    """
    heading, in_code = "", False
    line_end = text.find("\n", offset)
    for line in text[: line_end if line_end != -1 else len(text)].splitlines():
        if _FENCE.match(line):
            in_code = not in_code
        elif not in_code and (found := _HEADING.match(line)):
            heading = found.group(1).strip(" #*")
    return heading


def _stem(word: str) -> str:
    """Drop common endings, so "encrypting files" also finds "encrypted file"."""
    if word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if word.endswith("ies") and len(word) > 5:
        return word[:-3]
    for ending in ("ing", "ed"):
        stem = word.removesuffix(ending)
        if stem != word and len(stem) >= 4:
            doubled = stem[-1] == stem[-2] and stem[-1] not in "ls"
            return stem[:-1] if doubled else stem
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def _positions(lowered: str, term: str) -> list[int]:
    """Where words that begin with `term` start; short terms must be the whole word."""
    return [p for p in _find_all(lowered, term) if _is_word_match(lowered, p, term)]


def _is_word_match(lowered: str, position: int, term: str) -> bool:
    if position and lowered[position - 1].isalnum():
        return False
    if len(term) > _WHOLE_WORD_MAX:
        return True
    after = lowered[position + len(term) : position + len(term) + 1]
    return not (after.isalnum() or after in ("+", "#", "_"))


def _find_all(text: str, wanted: str) -> Iterable[int]:
    if not wanted:
        return
    position = text.find(wanted)
    while position != -1:
        yield position
        position = text.find(wanted, position + len(wanted))


def _lower_same_length(text: str) -> str:
    """Lower case without moving any character, so positions still fit the original."""
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    return "".join(low if len(low := char.lower()) == 1 else char for char in text)


def _is_listing(window: str) -> bool:
    """True for index and contents pages, which name every topic but explain none."""
    if "....." in window or ". . . ." in window:
        return True
    digits = sum(char.isdigit() for char in window)
    return digits > _LISTING_DIGIT_SHARE * max(len(window), 1)


def _capped(ranked: Iterable[RankedWindow], limit: int, per_source: int) -> list[RankedWindow]:
    chosen: list[RankedWindow] = []
    used: Counter[str] = Counter()
    for item in ranked:
        if len(chosen) == limit:
            break
        if used[item.source] < per_source:
            used[item.source] += 1
            chosen.append(item)
    return chosen


def _next_space(text: str, start: int, limit: int) -> int:
    for position in range(start, limit):
        if text[position].isspace():
            return position + 1
    return start
