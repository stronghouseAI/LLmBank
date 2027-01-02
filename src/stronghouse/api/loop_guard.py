"""End a streamed chat reply once the model is stuck repeating itself."""

from __future__ import annotations

import codecs
import json
import logging
from collections.abc import Iterator

from stronghouse.core.jobs import split_sse
from stronghouse.core.repetition import RepetitionWatch

log = logging.getLogger(__name__)

WATCHED_FIELDS = ("content", "reasoning_content")


def stop_loops(stream: Iterator[bytes]) -> Iterator[bytes]:
    """Pass the engine's stream through unchanged, ending it early if the reply is stuck.

    The last event is then {"loop": {"field": ..., "drop": N}}: cut N characters (Unicode
    code points) off the end of that field to keep one copy of the repeated block.
    """
    watches = {name: RepetitionWatch() for name in WATCHED_FIELDS}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    for chunk in stream:
        yield chunk
        events, buffer = split_sse(buffer + decoder.decode(chunk))
        for name, piece in _pieces(events):
            drop = watches[name].add(piece)
            if drop is not None:
                log.warning("stopped a reply that kept repeating itself")
                event = json.dumps({"loop": {"field": name, "drop": drop}})
                yield f"\n\ndata: {event}\n\n".encode()
                return


def _pieces(events: list[dict]) -> Iterator[tuple[str, str]]:
    """Each bit of answer or thinking text in these events, in order."""
    for event in events:
        delta = (event.get("choices") or [{}])[0].get("delta") or {}
        for name in WATCHED_FIELDS:
            if delta.get(name):
                yield name, delta[name]
