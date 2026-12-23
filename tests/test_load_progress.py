"""Reading llama-server's loading events."""

import json

import pytest

from stronghouse.core.load_progress import load_fraction


def event(progress):
    data = {"status": "loading", "progress": progress}
    return "data: " + json.dumps({"model": "m", "event": "status_change", "data": data})


def test_one_stage():
    line = event({"stages": ["text_model"], "current": "text_model", "value": 0.42})
    assert load_fraction(line) == pytest.approx(0.42)


def test_later_stages_count_the_earlier_ones_as_done():
    stages = ["text_model", "mmproj_model"]
    line = event({"stages": stages, "current": "mmproj_model", "value": 0.5})
    assert load_fraction(line) == pytest.approx(0.75)


@pytest.mark.parametrize(
    "line",
    ["", ": ping", "data: not json", 'data: {"data": {"status": "loading"}}', event(None)],
)
def test_anything_else_means_unknown(line):
    assert load_fraction(line) is None
