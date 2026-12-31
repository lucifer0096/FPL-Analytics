"""Conformal interval tests (Muse issue #21)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import conformal  # noqa: E402


def test_band_assignment_and_interval_clipping():
    assert conformal.band_for_prediction(0.2) == "0-0.5"
    assert conformal.band_for_prediction(1.0) == "0.5-1.5"
    assert conformal.band_for_prediction(2.0) == "1.5-3"
    assert conformal.band_for_prediction(5.0) == "3+"
    lo, hi = conformal.prediction_interval(0.4, (-1.7, 2.2))
    assert lo == 0.0  # clipped: points cannot be negative
    assert hi == pytest.approx(2.6)


def test_expanding_coverage_synthetic():
    rng = np.random.default_rng(7)
    rows = []
    for gw in range(1, 7):
        for _ in range(200):
            pred = float(rng.uniform(0, 6))
            actual = max(0.0, pred + rng.normal(0, 1.5))
            rows.append({"gameweek": gw, "prediction": pred, "actual": actual,
                         "played": 1 if actual > 0 else 0})
    result = conformal.expanding_coverage(pd.DataFrame(rows), alpha=0.2)
    assert result["per_gameweek"][1]["coverage"] is None  # no prior residuals yet
    assert result["expanding_coverage"] == pytest.approx(0.8, abs=0.06)


def test_committed_conformal_block_coverage():
    path = os.path.join(conformal.BASE_DIR, "data", "scorecard", "conformal_2026-27.json")
    if not os.path.exists(path):
        pytest.skip("conformal JSON not generated yet")
    with open(path, encoding="utf-8") as f:
        block = json.load(f)
    assert block["label"] == "walk_forward_calibration"
    assert block["target_coverage"] == 0.8
    # Acceptance: expanding coverage within +-3pts of target (pooled calibration)
    assert abs(block["expanding_coverage"] - 0.8) <= 0.03
    # Banded subgroup coverage is reported honestly (played nearer target than pooled)
    assert block["banded_subgroup_coverage"]["played"]["coverage"] > block["subgroup_coverage"]["played"]["coverage"]
    assert set(block["band_quantiles"]) == {"0-0.5", "0.5-1.5", "1.5-3", "3+"}
