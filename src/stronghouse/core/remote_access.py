"""Who may use the phone remote: token check, origin check and sign-in throttling.

Pure logic with no I/O. The remote can open a shell on this computer, so every rule
about who gets in lives here, where it can be tested on its own.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MAX_FAILURES = 5
LOCKOUT_SECONDS = 60.0


def token_matches(given: str | None, expected: str) -> bool:
    """Compare in constant time, so response timing does not leak the token."""
    return bool(given) and hmac.compare_digest(given.encode(), expected.encode())


def same_origin(origin: str | None, host: str | None) -> bool:
    """Whether a browser request came from the remote's own page.

    Browsers send Origin on every POST and WebSocket. Another website open on the phone
    would send its own origin, so it cannot drive the remote with the sign-in cookie.
    """
    if not origin or not host:
        return False
    return urlsplit(origin).netloc.lower() == host.lower()


@dataclass
class LoginThrottle:
    """Lock sign-in for a while after several wrong tokens in a row.

    One counter for everyone: behind `tailscale serve` all requests come from
    127.0.0.1, so there is no address to tell callers apart by.
    """

    failures: int = 0
    locked_until: float = field(default=0.0)

    def is_locked(self, now: float) -> bool:
        return now < self.locked_until

    def record(self, ok: bool, now: float) -> None:
        if ok:
            self.failures = 0
            return
        self.failures += 1
        if self.failures >= MAX_FAILURES:
            self.failures = 0
            self.locked_until = now + LOCKOUT_SECONDS
