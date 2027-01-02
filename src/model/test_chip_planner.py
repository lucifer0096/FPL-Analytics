"""Chip planner tests (Muse issue #30)."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chip_planner  # noqa: E402
from optimizer import optimize_squad  # noqa: E402


def _synthetic_pool():
    """A small valid FPL-rules pool: 2 GK (cost 20, pts 5), 5 DEF (cost 4,
    pts 1), 5 MID (cost 4, pts 1), 3 FWD (cost 5, pts 4) -> total cost 95,
    total pts 32; plus one extra player (cost 1, pts 0) that must never be
    picked (squad is exactly 15)."""
    rows = []
    for i in range(2):
        rows.append({"player_id": 100 + i, "position": "GK", "team": f"TeamGK{i}",
                      "cost": 20.0, "predicted_points": 5.0})
    for i in range(5):
        rows.append({"player_id": 200 + i, "position": "DEF", "team": f"TeamDEF{i}",
                      "cost": 4.0, "predicted_points": 1.0})
    for i in range(5):
        rows.append({"player_id": 300 + i, "position": "MID", "team": f"TeamMID{i}",
                      "cost": 4.0, "predicted_points": 1.0})
    for i in range(3):
        rows.append({"player_id": 400 + i, "position": "FWD", "team": f"TeamFWD{i}",
                      "cost": 5.0, "predicted_points": 4.0})
    rows.append({"player_id": 999, "position": "MID", "team": "TeamExtra",
                  "cost": 1.0, "predicted_points": 0.0})
    return pd.DataFrame(rows, columns=["player_id", "position", "team", "cost", "predicted_points"])


def test_best_squad_total_synthetic():
    pool = _synthetic_pool()
    total = chip_planner.best_squad_total(pool)
    assert total is not None
    assert total == pytest.approx(32.0, abs=1e-6)
    # The extra player must not be in the optimal squad.
    squad = optimize_squad(pool)
    assert 999 not in set(squad["player_id"].astype(int))


def test_current_total_subset():
    pool = _synthetic_pool()
    ids = {100, 101, 200, 201, 300, 301, 400, 401, 402}  # 9 of the 15 chosen
    total = chip_planner.current_total(ids, pool)
    expected = 5.0 + 5.0 + 1.0 + 1.0 + 1.0 + 1.0 + 4.0 + 4.0 + 4.0
    assert total == pytest.approx(expected, abs=1e-6)


def test_squad_player_ids():
    df = pd.DataFrame({"player_id": [1, 2, None, "x"]})
    assert chip_planner.squad_player_ids(df) == {1, 2}
    assert chip_planner.squad_player_ids(None) == set()
    assert chip_planner.squad_player_ids(pd.DataFrame({"a": [1]})) == set()


def test_build_chip_plan_real_data():
    base_dir = chip_planner.default_base_dir()
    if not os.path.exists(os.path.join(base_dir, "data", "dashboard_bootstrap.json")):
        pytest.skip("bootstrap not available")
    ctx = chip_planner.load_base(base_dir)
    bootstrap = ctx["bootstrap"]
    pool = chip_planner.real_pool(bootstrap)
    squad = optimize_squad(pool)
    squad_df = squad[["player_id"]].copy()
    plan = chip_planner.build_chip_plan(squad_df, max_gws=3)
    assert plan["note"] is None
    assert plan["gws"] == [19, 20, 21]
    assert len(plan["rows"]) == 3
    assert plan["rows"][0]["source"] == "real"
    assert all(r["source"] == "model" for r in plan["rows"][1:])
    for r in plan["rows"][1:]:
        assert r["agreement"] is not None
        assert r["agreement"]["n"] > 0
    # Assumption list is exposed for the UI.
    assert len(plan["assumptions"]) >= 5
    rec = plan["recommendation"]
    assert rec is not None
    gains = [r["expected_gain"] for r in plan["rows"] if r["expected_gain"] is not None]
    assert rec["expected_gain"] == max(gains)
    # First row is the real ep_next GW: it has no agreement.
    assert plan["rows"][0]["agreement"] is None
