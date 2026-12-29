"""Offline tests for the walk-forward runner (Muse issue #16 part 1).

Covers: input loading, the real fixture-difficulty fill, the leakage check
(no GW k row's features may depend on rows with GW >= k), and a small
run of the expanding-window evaluation (GW1-2) written to a temp path.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import walkforward  # noqa: E402


@pytest.fixture(scope="module")
def inputs():
    return walkforward.load_inputs()


def test_load_inputs(inputs):
    hist, live_raw, live_feat, fixtures_df = inputs
    assert len(hist) > 0
    assert len(live_raw) > 0
    assert set(live_feat["GW"].unique()) >= {1, 2, 3}


def test_real_fixture_difficulty_applied(inputs):
    hist, live_raw, live_feat, fixtures_df = inputs
    # Rows with a known fixture now carry the real difficulty values.
    with_fixture = live_feat[live_feat["fixture"].notna()]
    assert (with_fixture["fixture_difficulty"].notna()).sum() > 0


def test_leakage_check_passes_for_early_gws(inputs):
    hist, live_raw, live_feat, fixtures_df = inputs
    for k in (1, 2, 3, 5, 8):
        assert walkforward.check_gw_leakage(live_raw, live_feat, k, fixtures_df) is True


def test_evaluate_gw_first_gw(inputs):
    hist, live_raw, live_feat, fixtures_df = inputs
    result = walkforward.evaluate_gw(hist, live_feat, 1)
    assert result["gw"] == 1
    assert result["n"] > 0
    assert result["model_mae"] >= 0
    assert result["naive_mae"] >= 0
    # The naive baseline is the player's own rolling-5 average.
    val_rows = live_feat[live_feat["GW"] == 1]
    naive = walkforward.naive_baseline_for(val_rows).to_numpy(dtype=float)
    assert len(naive) == result["n"]


def test_run_walkforward_report(tmp_path, inputs):
    out = str(tmp_path / "walkforward.json")
    payload = walkforward.run_walkforward(max_gw=2, out_path=out)
    assert [g["gw"] for g in payload["gameweeks"]] == [1, 2]
    assert payload["pooled"]["n"] > 0
    assert all(c["ok"] for c in payload["leakage_checks"])
    # The report file was written.
    import json
    with open(out, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["label"] == "walk_forward"
    assert [g["gw"] for g in saved["gameweeks"]] == [1, 2]
