"""Which books the next check looks at, and when a weekly check is due. Pure functions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from stronghouse.core.book_points import Point

WEEK = timedelta(days=7)
# Old security advice can do harm, so these books go first.
_SECURITY = re.compile(
    r"hack|secur|crypt|penetration|pentest|malware|firewall|forensic|exploit|rootkit|attack|"
    r"privacy|pgp|metasploit|wireless|packet|intrusion|reconnaissance|tangled web|bug hunter",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BookRecord:
    """What is remembered about a checked book."""

    checked: str  # ISO time
    size: int  # of the file, to notice a new version of it
    points: list[Point] = field(default_factory=list)


def pick_books(sizes: dict[str, int], records: dict[str, BookRecord], count: int) -> list[str]:
    """The next titles: never checked or changed first, security first, then longest ago."""

    def order(title: str) -> tuple:
        record = records.get(title)
        current = record is not None and record.size == sizes[title]
        return (record.checked if current and record else "", not _SECURITY.search(title), title)

    return sorted(sizes, key=order)[:count]


def is_due(last_finished: str | None, now: datetime) -> bool:
    return last_finished is None or now - datetime.fromisoformat(last_finished) >= WEEK
