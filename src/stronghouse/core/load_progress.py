"""How far llama-server has got with loading, from its `/models/sse` events. Pure logic."""

from __future__ import annotations

import json


def load_fraction(line: str) -> float | None:
    """0..1 from one `data: {...}` event line, or None if it carries no load progress.

    A model with extra parts (a draft or vision model) loads in stages; each stage is
    an equal share of the whole.
    """
    if not line.startswith("data: "):
        return None
    try:
        progress = json.loads(line[len("data: ") :])["data"]["progress"]
        value = float(progress["value"])
        stages = progress.get("stages") or []
        if progress.get("current") in stages:
            value = (stages.index(progress["current"]) + value) / len(stages)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return max(0.0, min(value, 1.0))
