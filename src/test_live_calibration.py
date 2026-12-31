"""Live calibration + drift tests (Muse issue #22). Synthetic snapshots only."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scorecard  # noqa: E402


def _snapshot(gw, preds):
    return {
        "season": "2026-27", "gw": gw, "captured_at": "2026-01-01T00:00:00Z",
        "deadline_time": "2026-01-02T00:00:00Z", "label": "live_pre_deadline",
        "predictions": [
            {"player_id": pid, "predicted_points": pred, "naive_baseline": naive}
            for pid, pred, naive in preds
        ],
    }


def test_insufficient_live_data_status():
    payload = scorecard.build_scorecard("2026-27", [], {}, backtest={})
    assert payload["live"]["drift"]["status"] == "insufficient_live_data"
    assert payload["live"]["calibration"]["n"] == 0
    assert payload["live"]["calibration"]["bins"] == []


def test_calibration_and_ok_drift():
    snaps = [
        _snapshot(18, [(1, 4.0, 1.0), (2, 0.5, 0.0)]),
        _snapshot(19, [(1, 4.0, 1.0), (2, 0.5, 0.0)]),
    ]
    actuals = {18: {1: 4.0, 2: 0.0}, 19: {1: 5.0, 2: 1.0}}
    payload = scorecard.build_scorecard("2026-27", snaps, actuals, backtest={})
    live = payload["live"]
    assert live["scored_gws"] == 2
    cal = live["calibration"]
    assert cal["n"] == 4
    assert cal["mean_predicted"] == 2.25
    assert cal["mean_actual"] == 2.5
    assert cal["mean_bias"] == -0.25
    assert {b["band"] for b in cal["bins"]} == {"0.5-1.5", "3+"}
    # internal pairs must not leak into the public payload
    assert "_pairs" not in str(payload["live"]["per_gameweek"])
    assert live["drift"]["status"] == "ok"


def test_drift_alerts_fire():
    # Model much worse than naive over the rolling window + large positive bias.
    snaps = [
        _snapshot(18, [(1, 9.0, 4.0), (2, 9.0, 0.0)]),
        _snapshot(19, [(1, 9.0, 4.0), (2, 9.0, 0.0)]),
    ]
    actuals = {18: {1: 4.0, 2: 0.0}, 19: {1: 4.0, 2: 0.0}}
    payload = scorecard.build_scorecard("2026-27", snaps, actuals, backtest={})
    drift = payload["live"]["drift"]
    assert drift["status"] == "alert"
    assert len(drift["alerts"]) == 2
    assert drift["thresholds"]["max_abs_mean_bias_points"] == 0.5
