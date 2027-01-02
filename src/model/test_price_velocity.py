"""Price-change predictor from transfer velocity tests (Muse issue #31)."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import price_velocity  # noqa: E402


def _el(pid, now_cost, vin=0, vout=0, etype=1, web="P"):
    return {
        "id": pid,
        "web_name": web,
        "first_name": "F" + str(pid),
        "second_name": "S" + str(pid),
        "element_type": etype,
        "team": 1,
        "now_cost": now_cost,
        "transfers_in_event": vin,
        "transfers_out_event": vout,
    }


def _write_snapshots(base, snaps):
    """snaps: list of element lists, one file per snapshot (timestamps sort)."""
    d = os.path.join(base, "data", "raw", "2026-27", "bootstrap")
    os.makedirs(d, exist_ok=True)
    for i, els in enumerate(snaps):
        path = os.path.join(d, f"bootstrap_2026010{i + 1}T000000Z.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"elements": els}, f)


def test_element_velocity_and_threshold():
    assert price_velocity.element_velocity(_el(1, 60, vin=2)) == 2
    assert price_velocity.element_velocity(_el(1, 60, vout=1)) == -1
    assert price_velocity.element_velocity(_el(1, 60, vin=1, vout=1)) == 0
    # Threshold: |velocity| >= 1 is signalled.
    els = [_el(1, 60, vin=2), _el(2, 60, vout=3), _el(3, 60)]
    preds = price_velocity.predict_velocity(els)
    assert list(preds["player_id"]) == [1, 2]
    assert set(preds["predicted"]) == {"Rise", "Fall"}
    assert price_velocity.position_of(_el(1, 60, etype=1)) == "GK"
    assert price_velocity.position_of(_el(1, 60, etype=2)) == "DEF"


def test_backtest_hit_rates_synthetic(tmp_path):
    # Snapshot 1: pid 2 velocity +2 (should rise), pid 3 velocity -1 (should fall).
    # Snapshot 2: pid 2 falls, pid 3 falls.
    _write_snapshots(tmp_path, [
        [_el(1, 60), _el(2, 60, vin=2), _el(3, 60, vout=1)],
        [_el(1, 61), _el(2, 58), _el(3, 55)],
    ])
    paths = price_velocity.snapshot_paths(str(tmp_path))
    assert len(paths) == 2
    bt = price_velocity.backtest_hit_rates(paths)
    assert bt["windows"] == 1
    assert bt["rise"]["n"] == 1 and bt["rise"]["hit"] == 0 and bt["rise"]["rate"] == 0.0
    assert bt["fall"]["n"] == 1 and bt["fall"]["hit"] == 1 and bt["fall"]["rate"] == 1.0


def test_build_report_synthetic(tmp_path):
    _write_snapshots(tmp_path, [
        [_el(1, 60), _el(2, 60, vin=2), _el(3, 60, vout=1)],
        [_el(1, 61), _el(2, 58), _el(3, 55), _el(9, 70, vin=5)],
    ])
    report = price_velocity.build_report(str(tmp_path))
    assert report["base_dir"] == str(tmp_path)
    assert report["threshold"] == 1
    assert report["backtest"]["windows"] == 1
    # Current elements come from the latest snapshot: pid 9 has velocity +5.
    assert list(report["predictions"]["player_id"]) == [9]
    assert report["predictions"].iloc[0]["predicted"] == "Rise"
    assert len(report["assumptions"]) >= 4


def test_real_committed_data_available():
    base = price_velocity.default_base_dir()
    if not price_velocity.snapshot_paths(base):
        pytest.skip("no committed bootstrap snapshots")
    report = price_velocity.build_report(base)
    bt = report["backtest"]
    assert bt["windows"] > 0
    for direction in ("rise", "fall"):
        assert bt[direction]["n"] > 0
        assert 0.0 <= bt[direction]["rate"] <= 1.0
    # Current predictions come from the latest snapshot's elements.
    assert len(report["predictions"]) > 0
