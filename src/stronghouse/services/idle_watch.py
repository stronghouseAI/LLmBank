"""Notice when a person is using the model, so background work can keep out of the way."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import httpx

from stronghouse.services.engine import EngineActivity, EngineError


class ActivitySource(Protocol):
    def activity(self) -> EngineActivity: ...


class IdleWatch:
    """Counts how long the engine has done nothing but our own work.

    Covers every way of using the model, llama.cpp's own web page included, because it
    asks the engine. A build that does not report its activity counts as idle.
    """

    def __init__(self, engine: ActivitySource, clock: Callable[[], float] = time.monotonic) -> None:
        self._engine = engine
        self._clock = clock
        self._last: tuple[int, ...] | None = None
        self._last_used = clock()

    def idle_seconds(self) -> float:
        """Seconds since someone else used the model, as far as the checks so far saw."""
        activity = self._activity()
        if activity is not None and (activity.busy or activity.requests != self._last):
            self._last_used = self._clock()
            self._last = activity.requests
        return self._clock() - self._last_used

    def assume_free(self) -> None:
        """The person asked for the work now, so what they did before does not count."""
        activity = self._activity()
        self._last = activity.requests if activity else None
        self._last_used = float("-inf")

    def ignore_own_use(self) -> None:
        """Call right after our own request, so it is not taken for someone else's."""
        activity = self._activity()
        if activity is not None and not activity.busy:
            self._last = activity.requests

    def _activity(self) -> EngineActivity | None:
        try:
            return self._engine.activity()
        except (EngineError, httpx.HTTPError):
            return None
