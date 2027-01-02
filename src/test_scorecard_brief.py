"""Offline tests for the public model scorecard (#13) and weekly brief (#11)
modules. No network, no data/raw dependency -- only temp directories and
small in-memory fixtures plus the committed models/metrics.json."""

import csv
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))

import briefs  # noqa: E402
import scorecard  # noqa: E402


def _write_ledger(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "player_id", "total_points"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_snapshot_is_write_once_and_refuses_after_deadline(tmp_path):
    preds = [
        {"player_id": 1, "name": "A", "position": "MID", "team": "Arsenal",
         "predicted_points": 5.0, "naive_baseline": 4.0, "fpl_ep_next": 4.5},
        {"player_id": 2, "name": "B", "position": "DEF", "team": "Chelsea",
         "predicted_points": 3.0, "naive_baseline": 2.5, "fpl_ep_next": 3.5},
    ]
    snap_dir = str(tmp_path / "snapshots")
    written, path = scorecard.capture_pre_deadline_snapshot(
        "2026-27", 10, "2026-11-01T12:00:00Z", preds,
        captured_at="2026-11-01T09:00:00Z", snapshots_dir=snap_dir,
    )
    assert written and os.path.exists(path)

    # A second capture for the same GW must not overwrite the immutable file.
    changed_preds = [dict(p, predicted_points=99.0) for p in preds]
    written2, _ = scorecard.capture_pre_deadline_snapshot(
        "2026-27", 10, "2026-11-01T12:00:00Z", changed_preds,
        captured_at="2026-11-01T10:00:00Z", snapshots_dir=snap_dir,
    )
    assert written2 is False
    stored = scorecard.load_snapshot("2026-27", 10, snapshots_dir=snap_dir)
    assert stored["predictions"][0]["predicted_points"] == 5.0
    assert stored["label"] == "live_pre_deadline"

    # Capturing at/after the deadline is refused outright (no retro-fitting).
    written3, reason = scorecard.capture_pre_deadline_snapshot(
        "2026-27", 11, "2026-11-08T12:00:00Z", preds,
        captured_at="2026-11-08T12:00:00Z", snapshots_dir=snap_dir,
    )
    assert written3 is False and "deadline" in reason
    assert not os.path.exists(scorecard.snapshot_path("2026-27", 11, snap_dir))


def test_scorecard_scores_rolling_and_season_with_sample_sizes(tmp_path):
    snap_dir = str(tmp_path / "snapshots")
    # Three scored gameweeks: GW1, GW2, GW3. Per-GW MAE:
    #   GW1 model |4-5|=1, naive |3-5|=2, fpl |6-5|=1
    #   GW2 model |3-2|=1, naive |1-2|=1, fpl |2-2|=0
    #   GW3 model |0-4|=4, naive |5-4|=1, fpl |3-4|=1
    # Season pooled model = (1+1+4)/3 = 2.0; naive = (2+1+1)/3 = 1.3333;
    # fpl = (1+0+1)/3 = 0.6667.
    actuals = {1: {1: 5}, 2: {1: 2}, 3: {1: 4}}
    for gw, preds in {
        1: [{"player_id": 1, "name": "A", "position": "MID", "team": "Arsenal",
             "predicted_points": 4, "naive_baseline": 3, "fpl_ep_next": 6}],
        2: [{"player_id": 1, "name": "A", "position": "MID", "team": "Arsenal",
             "predicted_points": 3, "naive_baseline": 1, "fpl_ep_next": 2}],
        3: [{"player_id": 1, "name": "A", "position": "MID", "team": "Arsenal",
             "predicted_points": 0, "naive_baseline": 5, "fpl_ep_next": 3}],
    }.items():
        ok, _ = scorecard.capture_pre_deadline_snapshot(
            "2026-27", gw, "2026-09-01T12:00:00Z", preds,
            captured_at="2026-08-30T12:00:00Z", snapshots_dir=snap_dir,
        )
        assert ok

    payload = scorecard.build_scorecard(
        "2026-27", scorecard.list_snapshots("2026-27", snap_dir), actuals,
        backtest={"label": "backtest", "model_mae": 0.9597},
        rolling_window=2, generated_at="2026-09-02T00:00:00Z",
    )
    live = payload["live"]
    assert live["scored_gws"] == 3
    assert live["season_to_date"]["model_mae"] == pytest.approx(2.0, abs=1e-4)
    assert live["season_to_date"]["naive_mae"] == pytest.approx(4 / 3, abs=1e-4)
    assert live["season_to_date"]["fpl_xp_mae"] == pytest.approx(2 / 3, abs=1e-4)
    assert live["season_to_date"]["n"] == 3
    # Rolling window = most recent 2 scored GWs (GW2, GW3): model (1+4)/2=2.5
    assert live["rolling"]["gws"] == [2, 3]
    assert live["rolling"]["model_mae"] == pytest.approx(2.5, abs=1e-4)
    assert live["rolling"]["n"] == 2
    # Backtest is a separate labelled block, never mixed into live.
    assert payload["backtest"]["label"] == "backtest"
    assert payload["backtest"]["model_mae"] == 0.9597
    assert payload["honesty_rules"]
    assert all(row["label"] == "live" for row in live["per_gameweek"])


def test_generate_scorecard_for_season_labels_backtest_and_leaves_unscored_games_out(tmp_path):
    snap_dir = str(tmp_path / "snapshots")
    ledger = str(tmp_path / "gw_ledger.csv")
    _write_ledger(ledger, [
        {"round": 1, "player_id": 1, "total_points": 5},
        {"round": 1, "player_id": 2, "total_points": 2},
    ])
    # One snapshot with no scored ledger row yet (GW2) + one scored (GW1).
    scorecard.capture_pre_deadline_snapshot(
        "2026-27", 1, "2026-09-01T12:00:00Z",
        [{"player_id": 1, "predicted_points": 4, "naive_baseline": 3, "fpl_ep_next": 5},
         {"player_id": 2, "predicted_points": 1, "naive_baseline": 1, "fpl_ep_next": 1}],
        captured_at="2026-08-30T12:00:00Z", snapshots_dir=snap_dir,
    )
    scorecard.capture_pre_deadline_snapshot(
        "2026-27", 2, "2026-09-08T12:00:00Z",
        [{"player_id": 1, "predicted_points": 4, "naive_baseline": 3, "fpl_ep_next": 5}],
        captured_at="2026-09-06T12:00:00Z", snapshots_dir=snap_dir,
    )
    out = str(tmp_path / "scorecard.json")
    payload, changed = scorecard.generate_scorecard_for_season(
        "2026-27", snapshots_dir=snap_dir, ledger_path=ledger,
        metrics_path=scorecard.METRICS_PATH, out_path=out,
        generated_at="2026-09-09T00:00:00Z",
    )
    assert changed
    assert payload["live"]["scored_gws"] == 1
    assert payload["live"]["pending_snapshot_gws"] == [2]
    assert payload["live"]["per_gameweek"][0]["gw"] == 1
    # The committed validation metrics are labelled backtest, not live.
    assert payload["backtest"]["label"] == "backtest"
    assert payload["backtest"]["model_mae"] == 0.9597
    assert payload["backtest"]["naive_mae"] == 1.0518
    assert payload["backtest"]["fpl_xp_mae"] == 1.0701
    assert payload["backtest"]["n_rows"] == 29757
    # Regenerating with identical content does not rewrite/commit.
    _, changed_again = scorecard.generate_scorecard_for_season(
        "2026-27", snapshots_dir=snap_dir, ledger_path=ledger,
        metrics_path=scorecard.METRICS_PATH, out_path=out,
        generated_at="2026-09-09T00:00:00Z",
    )
    assert changed_again is False


def _brief_fixture():
    bootstrap = {
        "events": [
            {"id": 10, "deadline_time": "2026-11-01T12:00:00Z", "is_next": True, "finished": False},
            {"id": 11, "deadline_time": "2026-11-08T12:00:00Z", "is_next": False, "finished": False},
        ],
        "teams": [
            {"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"},
            {"id": 3, "name": "Liverpool"}, {"id": 4, "name": "Everton"},
        ],
        "elements": [
            {"id": 1, "first_name": "Test", "second_name": "Star", "element_type": 3, "team": 1,
             "now_cost": 80, "cost_change_start": 6, "transfers_in_event": 1000, "transfers_out_event": 200},
            {"id": 2, "first_name": "Falling", "second_name": "Def", "element_type": 2, "team": 2,
             "now_cost": 45, "cost_change_start": -3, "transfers_in_event": 100, "transfers_out_event": 900},
        ],
        "chips": [{"name": "bench_boost", "start_event": 1, "stop_event": 19}],
    }
    fixtures_df = pd.DataFrame([
        {"event": 10, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4,
         "kickoff_time": "2026-11-01T14:00:00Z"},
        {"event": 10, "team_h": 3, "team_a": 4, "team_h_difficulty": 3, "team_a_difficulty": 3,
         "kickoff_time": "2026-11-01T16:00:00Z"},
        {"event": 11, "team_h": 2, "team_a": 3, "team_h_difficulty": 3, "team_a_difficulty": 3,
         "kickoff_time": "2026-11-08T14:00:00Z"},
        {"event": 11, "team_h": 4, "team_a": 1, "team_h_difficulty": 4, "team_a_difficulty": 2,
         "kickoff_time": "2026-11-08T16:00:00Z"},
    ])
    predictions = pd.DataFrame([
        {"player_id": 1, "name": "Test Star", "position": "MID", "team": "Arsenal",
         "cost": 8.0, "predicted_points": 6.4, "naive_baseline": 5.0, "fpl_ep_next": 5.8,
         "fixture_difficulty": 2, "was_home": True, "opponent_team": "Chelsea"},
        {"player_id": 2, "name": "Falling Def", "position": "DEF", "team": "Chelsea",
         "cost": 4.5, "predicted_points": 2.1, "naive_baseline": 1.8, "fpl_ep_next": 2.4,
         "fixture_difficulty": 4, "was_home": False, "opponent_team": "Arsenal"},
    ])
    return bootstrap, fixtures_df, predictions


def test_brief_renders_all_required_sections_from_fixture_data(tmp_path):
    bootstrap, fixtures_df, predictions = _brief_fixture()
    data = briefs.build_brief_data(
        "2026-27", 10, bootstrap, fixtures_df, predictions,
        generated_at="2026-10-31T09:00:00Z", fixture_window=2,
    )
    md = briefs.render_brief_markdown(data)
    for section in ("## Captaincy", "## Fixture swings", "## Price risers and fallers", "## Chip timing"):
        assert section in md
    assert "Test Star" in md and "6.40" in md
    assert "Arsenal" in md and "avg 2.00" in md
    assert "Test Star" in md and "+0.6" in md
    assert "Falling Def" in md and "-0.3" in md
    assert "bench_boost GW1–19" in md
    assert "blank" in md.lower() or "double" in md.lower() or "No blank or double" in md
    assert "decision support, not guarantees" in md

    wrote, path = briefs.write_brief(str(tmp_path / "briefs"), data)
    assert wrote and os.path.basename(path) == "gw10.md"
    # Archive lists the written brief and can read it back.
    entries = briefs.list_briefs(str(tmp_path / "briefs"))
    assert len(entries) == 1 and entries[0]["gw"] == 10
    assert "Test Star" in briefs.read_brief(path)

    # Blank/double note: a gameweek where a team has no fixture is flagged.
    fx_blank = fixtures_df[fixtures_df["event"] == 10].copy()
    boot_blank = dict(bootstrap, teams=bootstrap["teams"] + [{"id": 5, "name": "Blank FC"}])
    bd = briefs.blank_double_note(fx_blank, boot_blank, 10, n_gws=1)
    assert bd and "Blank FC" in bd[0]["blanks"]


def test_brief_handles_missing_model_predictions_honestly():
    bootstrap, fixtures_df, _ = _brief_fixture()
    data = briefs.build_brief_data(
        "2026-27", 10, bootstrap, fixtures_df, pd.DataFrame(),
        generated_at="2026-10-31T09:00:00Z", fixture_window=2,
    )
    md = briefs.render_brief_markdown(data)
    assert "Model xP predictions are unavailable" in md
    assert "## Fixture swings" in md
    assert "## Price risers and fallers" in md
    assert "## Chip timing" in md


def test_generate_scorecard_includes_walkforward_block(tmp_path, monkeypatch):
    import json
    wf = {
        "season": "2026-27",
        "label": "walk_forward",
        "generated_at": "2026-12-28T23:49:03Z",
        "honesty_rules": [],
        "gameweeks": [{"gw": 1, "n": 610, "model_mae": 1.8202, "naive_mae": 1.5705}],
        "pooled": {"n": 610, "model_mae": 1.8202, "naive_mae": 1.5705},
        "leakage_checks": [{"gw": 1, "ok": True}],
    }
    (tmp_path / "walkforward_2026-27.json").write_text(json.dumps(wf))
    monkeypatch.setattr(scorecard, "SCORECARD_DIR", str(tmp_path))
    out = str(tmp_path / "scorecard.json")
    payload, changed = scorecard.generate_scorecard_for_season(
        "2026-27", metrics_path=scorecard.METRICS_PATH,
        out_path=out, generated_at="2026-12-28T23:50:00Z",
    )
    assert changed
    assert payload["walk_forward"]["label"] == "walk_forward"
    assert payload["walk_forward"]["gameweeks"][0]["gw"] == 1
    # The walk-forward block is separate from the live block and is never
    # labelled "live".
    assert payload["live"]["label"] == "live"
    assert payload["walk_forward"]["label"] == "walk_forward"


def _capture_gws(tmp_path, gws):
    """Capture one immutable pre-deadline snapshot per GW in ``gws``."""
    snap_dir = str(tmp_path / "snapshots")
    preds = [{"player_id": 1, "name": "A", "position": "MID", "team": "Arsenal",
              "predicted_points": 4, "naive_baseline": 3, "fpl_ep_next": 5}]
    for gw in gws:
        ok, _ = scorecard.capture_pre_deadline_snapshot(
            "2026-27", gw, "2026-09-01T12:00:00Z", preds,
            captured_at="2026-08-30T12:00:00Z", snapshots_dir=snap_dir,
        )
        assert ok
    return snap_dir


def test_missed_snapshot_gws_only_from_first_snapshot_onward(tmp_path):
    # #28: completed GWs with ledger actuals but no pre-deadline snapshot are
    # "missed" -- but only from the first snapshot GW onward. Earlier GWs
    # predate the capture system and are deliberately never backfilled.
    snap_dir = _capture_gws(tmp_path, [18, 20])
    actuals = {17: {1: 3}, 18: {1: 5}, 19: {1: 2}, 20: {1: 4}}
    payload = scorecard.build_scorecard(
        "2026-27", scorecard.list_snapshots("2026-27", snap_dir), actuals,
        backtest={"label": "backtest"}, generated_at="2026-09-02T00:00:00Z",
    )
    assert payload["live"]["missed_snapshot_gws"] == [19]
    assert payload["live"]["pending_snapshot_gws"] == []


def test_no_snapshots_means_no_missed_gws(tmp_path):
    payload = scorecard.build_scorecard(
        "2026-27", [], {1: {1: 3}, 2: {1: 4}},
        backtest={"label": "backtest"}, generated_at="2026-09-02T00:00:00Z",
    )
    assert payload["live"]["missed_snapshot_gws"] == []
    assert payload["live"]["scored_gws"] == 0


def test_write_scorecard_ignores_generated_at_only_change(tmp_path):
    # #28: the collector regenerates the scorecard every run; a rebuild whose
    # only difference is the generated_at stamp must not rewrite/recommit.
    import json
    out = str(tmp_path / "scorecard.json")
    base = {"season": "2026-27", "live": {"scored_gws": 1}}
    assert scorecard.write_scorecard_if_changed(
        dict(base, generated_at="2026-09-02T00:00:00Z"), path=out)
    assert not scorecard.write_scorecard_if_changed(
        dict(base, generated_at="2026-09-03T00:00:00Z"), path=out)
    stored = json.loads(open(out, encoding="utf-8").read())
    assert stored["generated_at"] == "2026-09-02T00:00:00Z"
    # A real payload change still writes.
    assert scorecard.write_scorecard_if_changed(
        {"season": "2026-27", "live": {"scored_gws": 2},
         "generated_at": "2026-09-04T00:00:00Z"}, path=out)
