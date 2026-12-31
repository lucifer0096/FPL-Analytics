"""Offline tests for the walk-forward error decomposition (Muse issue #25)."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import error_decomposition as ed  # noqa: E402


def _synthetic_rows():
    return pd.DataFrame([
        # played, home, DEF, £4.5
        {"gameweek": 1, "prediction": 2.0, "actual": 4.0, "baseline": 1.0, "minutes": 90,
         "position": "DEF", "price_band": "<5.0", "was_home": True},
        # played, away, MID, £7.5
        {"gameweek": 1, "prediction": 3.0, "actual": 3.0, "baseline": 5.0, "minutes": 30,
         "position": "MID", "price_band": "7.0-8.9", "was_home": False},
        # DNP, away, GK, £5.5
        {"gameweek": 1, "prediction": 1.0, "actual": 0.0, "baseline": 0.0, "minutes": 0,
         "position": "GK", "price_band": "5.0-6.9", "was_home": False},
    ])


def test_price_band_and_minutes_bucket():
    assert ed.price_band(40) == "<5.0"
    assert ed.price_band(55) == "5.0-6.9"
    assert ed.price_band(75) == "7.0-8.9"
    assert ed.price_band(120) == "9.0+"
    assert ed.minutes_bucket(0) == "0 (DNP)"
    assert ed.minutes_bucket(59) == "1-59"
    assert ed.minutes_bucket(60) == "60+"


def test_subgroup_decomposition_shape():
    payload = ed.subgroup_decomposition(_synthetic_rows())
    assert payload["label"] == "walk_forward"
    assert payload["n"] == 3
    assert payload["pooled"]["n"] == 3
    part = payload["decompositions"]["participation"]
    assert part["played"]["n"] == 2
    assert part["did_not_play"]["n"] == 1
    assert part["did_not_play"]["model_mae"] == 1.0
    assert part["did_not_play"]["naive_mae"] == 0.0
    assert payload["decompositions"]["position"]["DEF"]["n"] == 1
    assert payload["decompositions"]["venue"]["home"]["n"] == 1
    assert payload["trialgate_reference"]["played"]["n"] == 4936


def test_committed_decomposition_matches_trialgate_reference():
    """The committed JSON must reproduce the TrialGate participation split
    (within rounding from the 4-decimal export predictions)."""
    path = os.path.join(ed.walkforward._default_base_dir(), "data", "scorecard", "error_decomposition_2026-27.json")
    if not os.path.exists(path):
        pytest.skip("error decomposition JSON not generated yet")
    import json
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    part = payload["decompositions"]["participation"]
    ref = payload["trialgate_reference"]
    assert part["played"]["n"] == ref["played"]["n"] == 4936
    assert part["did_not_play"]["n"] == ref["did_not_play"]["n"] == 5700
    # full-precision regeneration may differ from the 4-decimal CSV by <=0.001
    assert abs(part["played"]["model_mae"] - ref["played"]["model_mae"]) < 0.002
    assert abs(part["did_not_play"]["model_mae"] - ref["did_not_play"]["model_mae"]) < 0.002
    for dim in ("position", "price_band", "minutes_bucket", "venue"):
        assert payload["decompositions"][dim], dim
