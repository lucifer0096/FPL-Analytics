"""Offline tests for the xP experiment variants (Muse issue #17).

Only the cheap pure helpers are tested here; the full experiment run
(``run_experiments``) retrains several LightGBM models and is run as a
script / CI step, not in the unit suite.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xp_experiments as xe  # noqa: E402


def test_data_blocked_entries():
    ids = [d["id"] for d in xe.DATA_BLOCKED]
    assert set(ids) == {"xG_xA_features", "set_piece_taker_flags", "elo_features"}


def test_minutes_bucket_codes_use_lagged_minutes():
    df = pd.DataFrame({"minutes_last_gw": [0.0, 30.0, np.nan, 90.0, 45.0]})
    codes = xe.minutes_bucket_codes(df)
    assert codes.tolist()[:2] == [0, 1]
    assert pd.isna(codes.tolist()[2])
    assert codes.tolist()[3] == 2
    assert codes.tolist()[4] == 1


def test_price_band_codes():
    df = pd.DataFrame({"value": [50.0, 60.0, 200.0, 1000.0]})
    codes = xe.price_band_codes(df)
    labels = ["budget", "low-mid", "mid", "mid-high", "premium"]
    assert codes.tolist() == [labels.index(c) for c in ["low-mid", "mid", "premium", "premium"]]


def test_build_X_with_extra_column():
    base = {c: [0] * 3 for c in xe.train.FEATURE_COLUMNS}
    base["position"] = ["MID"] * 3
    df = pd.DataFrame(base)
    X = xe.build_X(df, extra_cols=["minutes_bucket"])
    assert "position" in X.columns
    assert "minutes_bucket" not in X.columns  # not present in df


def test_naive_baseline():
    df = pd.DataFrame({"total_points_avg_last_5": [1.0, np.nan, 3.0, -2.0]})
    naive = xe.naive_baseline(df)
    assert naive.tolist()[:1] == [1.0]
    assert naive.tolist()[1] == 0.0
    assert naive.tolist()[2] == 3.0
    assert naive.tolist()[3] == 0.0  # clipped at 0
