"""The private mode switch: one setting for the whole app, remembered between runs.

It is stored as an empty marker file, so a restart never turns private mode off
without the person noticing. See docs/adr/0020-private-mode.md.
"""

from __future__ import annotations

import logging
from pathlib import Path


class PrivateMode:
    def __init__(self, marker: Path, start_on: bool = False) -> None:
        self._marker = marker
        self._on = start_on or marker.exists()

    @property
    def on(self) -> bool:
        return self._on

    def set(self, on: bool) -> None:
        """Turn private mode on or off, now and for the next start.

        Raises:
            OSError: if the choice cannot be stored. The mode then stays on, never off.
        """
        if on:
            self._on = True
            self._marker.parent.mkdir(parents=True, exist_ok=True)
            self._marker.touch()
        else:
            self._marker.unlink(missing_ok=True)
            self._on = False


class HidePrivateRequests(logging.Filter):
    """Drops web server access lines while private: their addresses can hold search words."""

    def __init__(self, private: PrivateMode) -> None:
        super().__init__()
        self._private = private

    def filter(self, _record: logging.LogRecord) -> bool:
        return not self._private.on
