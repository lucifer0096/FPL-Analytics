"""Offline tests for the two-stage walk-forward evaluator (Muse issue #20)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import walkforward  # noqa: E402
import walkforward_two_stage as wts  # noqa: E402


def test_calibration_by_decile():
    proba = np.array([0.05, 0.15, 0.5, 0.95])
    played = np.array([0.0, 0.0, 1.0, 1.0])
    rows = wts.calibration_by_decile(played, proba, n_bins=4)
    assert rows[0]["observed_play_rate"] == 0.0
    assert rows[-1]["observed_play_rate"] == 1.0
    assert all(0.0 <= r["predicted_play_rate"] <= 1.0 for r in rows)


@pytest.fixture(scope="module")
def inputs():
    return walkforward.load_inputs()


def test_evaluate_gw_two_stage_first_gw(inputs):
    hist, _live_raw, live_feat, _fx = inputs
    result = wts.evaluate_gw_two_stage(hist, live_feat, 1)
    assert result["gw"] == 1
    assert result["n"] > 0
    assert result["model_mae"] >= 0
    # probabilities are valid and predictions are the clipped combination
    assert np.all((result["_proba"] >= 0) & (result["_proba"] <= 1))
    assert np.all(result["_preds"] >= 0)
    # identical observations to the single-stage evaluator
    single = walkforward.evaluate_gw(hist, live_feat, 1)
    assert result["n"] == single["n"]
    assert np.allclose(result["_y_true"], single["_y_true"])
    assert np.allclose(result["_naive"], single["_naive"])
