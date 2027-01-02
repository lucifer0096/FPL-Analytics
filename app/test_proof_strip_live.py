"""Offline tests for the proof-strip live chips (issue #28).

``shared.live_proof_chips`` is a pure builder over the scorecard ``live``
block: the rolling 5-GW headline appears only once the window is full, the
season MAE appears once any gameweek is scored, and a missed snapshot is
flagged loudly. Numbers are fixture values only -- nothing here touches the
network or the committed scorecard file.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import shared  # noqa: E402


def _live(scored_gws, rolling_mae=None, rolling_naive=None,
          season_mae=None, season_naive=None, pending=None, missed=None,
          window=5):
    return {
        "scored_gws": scored_gws,
        "pending_snapshot_gws": pending or [],
        "missed_snapshot_gws": missed or [],
        "rolling_window": window,
        "rolling": {"model_mae": rolling_mae, "naive_mae": rolling_naive},
        "season_to_date": {"model_mae": season_mae, "naive_mae": season_naive},
        "drift": {"status": "insufficient_live_data"},
    }


def test_no_scored_gws_shows_only_counts_chip():
    chips = shared.live_proof_chips(_live(0, pending=[18, 19]))
    joined = " ".join(chips)
    assert "0 GWs scored · 2 pending" in joined
    assert "Live rolling" not in joined
    assert "Live season" not in joined


def test_partial_window_shows_season_but_not_rolling_headline():
    chips = shared.live_proof_chips(
        _live(2, rolling_mae=1.100, rolling_naive=1.300,
              season_mae=1.200, season_naive=1.400))
    joined = " ".join(chips)
    assert "Live season" in joined
    assert "MAE 1.200 vs naive 1.400" in joined
    # Window not full (2 < 5): the rolling headline must not appear.
    assert "Live rolling" not in joined


def test_full_window_shows_rolling_headline_and_season_alongside():
    chips = shared.live_proof_chips(
        _live(5, rolling_mae=1.100, rolling_naive=1.300,
              season_mae=1.200, season_naive=1.400))
    joined = " ".join(chips)
    assert "Live rolling 5-GW" in joined
    assert "MAE 1.100 vs naive 1.300" in joined
    assert "Live season" in joined
    assert "MAE 1.200 vs naive 1.400" in joined


def test_missed_snapshot_chip_is_loud():
    chips = shared.live_proof_chips(_live(5, missed=[20, 22]))
    joined = " ".join(chips)
    assert "Snapshot missed" in joined
    assert "GW20, GW22 — live record incomplete" in joined
