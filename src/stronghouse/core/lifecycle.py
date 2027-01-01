"""Compare the software versions a book uses with the published end-of-support dates.

No model is involved: dates and versions are matched by code, so they cannot be made up.
Pure functions. See docs/adr/0025-book-check.md.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from stronghouse.core.freshness_sources import Product

# Fewer mentions than this are usually history or an aside, not what the book teaches.
MIN_MENTIONS = 8
_SHOWN_SUPPORTED = 3


@dataclass(frozen=True)
class Release:
    name: str  # e.g. "10.04"
    ended: bool
    ended_on: str | None
    supported: bool


@dataclass(frozen=True)
class VersionUse:
    """A version the book is about or mentions often."""

    version: str
    mentions: int
    first_offset: int


@dataclass(frozen=True)
class EndOfSupport:
    use: VersionUse
    now: str


def parse_releases(body: str) -> list[Release]:
    """Read an endoflife.date product answer (API v1).

    Raises:
        ValueError: if it does not have the expected shape.
    """
    try:
        releases = json.loads(body)["result"]["releases"]
        return [
            Release(
                name=str(item["name"]),
                ended=item["isEol"] is True,
                ended_on=item.get("eolFrom"),
                supported=item.get("isMaintained") is True,
            )
            for item in releases
        ]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Unexpected answer from the support dates site: {error!r}") from error


def versions_used(product: Product, title: str, text: str) -> list[VersionUse]:
    """The versions a book is about, most mentioned first.

    Versions in the title decide alone. Otherwise a version counts if it is mentioned
    often, and at least half as often as the most mentioned one.
    """
    counts: Counter[str] = Counter()
    first: dict[str, int] = {}
    for match in product.pattern.finditer(text):
        counts[match[1]] += 1
        first.setdefault(match[1], match.start())
    in_title = list(dict.fromkeys(match[1] for match in product.pattern.finditer(title)))
    if in_title:
        return [VersionUse(v, counts[v], first.get(v, 0)) for v in in_title]
    enough = max(MIN_MENTIONS, max(counts.values(), default=0) / 2)
    return [VersionUse(v, n, first[v]) for v, n in counts.most_common() if n >= enough]


def end_of_support(
    product: Product, uses: list[VersionUse], releases: list[Release]
) -> EndOfSupport | None:
    """The first of the book's versions that is no longer supported, if any."""
    for use in uses:
        ended = _ended(product.names.get(use.version, use.version), releases)
        if ended:
            # "11-26h2-e" and "11-26h2-w" are both Windows 11.
            names = (r.name.split("-")[0] for r in releases if r.supported)
            supported = list(dict.fromkeys(names))[:_SHOWN_SUPPORTED]
            today = f" Supported now: {', '.join(supported)}." if supported else ""
            return EndOfSupport(use, ended + today)
    return None


def _ended(version: str, releases: list[Release]) -> str | None:
    """A sentence saying support ended, or None if it has not or is not known."""
    matches = [r for r in releases if _same_line(version, r.name)]
    if matches:
        if not all(release.ended for release in matches):
            return None
        last = max((r.ended_on for r in matches if r.ended_on), default=None)
        return f"Support ended on {last}." if last else "Support has ended."
    oldest = min(
        (r for r in releases if _numbers(r.name)), key=lambda r: _numbers(r.name), default=None
    )
    wanted = _numbers(version)
    if oldest and wanted and wanted < _numbers(oldest.name) and oldest.ended:
        when = f" on {oldest.ended_on}" if oldest.ended_on else ""
        return f"Support has ended; even the later {oldest.name} lost support{when}."
    return None


def _same_line(version: str, release: str) -> bool:
    """3.6.1 belongs to release 3.6, and "2" stands for every 2.x release."""
    return (
        version == release or version.startswith(release + ".") or release.startswith(version + ".")
    )


def _numbers(name: str) -> tuple[int, ...]:
    pieces = name.split(".")
    return tuple(map(int, pieces)) if all(piece.isdigit() for piece in pieces) else ()
