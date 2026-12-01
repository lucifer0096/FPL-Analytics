"""Deterministic tests for collector state decisions."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import refresh_dashboard_fallbacks as refresh
import snapshot


def test_latest_live_gameweek_includes_current_event():
    bootstrap = {
        "events": [
            {"id": 1, "finished": True, "data_checked": True, "is_current": False},
            {"id": 2, "finished": False, "data_checked": False, "is_current": True},
        ]
    }
    assert snapshot._latest_live_gw(bootstrap) == 2


def test_latest_data_checked_gameweek_excludes_unchecked_current_event():
    bootstrap = {
        "events": [
            {"id": 1, "finished": True, "data_checked": True},
            {"id": 2, "finished": True, "data_checked": False},
        ]
    }
    assert snapshot._latest_data_checked_gw(bootstrap) == 1


def test_season_label_uses_first_deadline_year():
    bootstrap = {"events": [{"deadline_time": "2026-08-21T17:30:00Z"}]}
    assert snapshot._season_label(bootstrap) == "2026-27"


GW_FIELDS = ["element", "fixture", "opponent_team", "total_points",
             "was_home", "kickoff_time", "team_h_score", "team_a_score",
             "round", "modified", "minutes", "goals_scored", "assists",
             "clean_sheets", "goals_conceded", "own_goals",
             "penalties_saved", "penalties_missed", "yellow_cards",
             "red_cards", "saves", "bonus", "bps", "expected_goals",
             "expected_assists", "value", "selected", "transfers_in",
             "transfers_out", "player_id", "web_name", "element_type"]

REDUNDANT = ["element", "modified", "team_h_score", "team_a_score",
             "own_goals", "penalties_saved", "penalties_missed"]


def _write_gw_history(raw_dir: Path, season: str, rows: list) -> Path:
    """data/raw-shaped gw_history.csv (the collector's own output)."""
    season_dir = raw_dir / season
    season_dir.mkdir(parents=True, exist_ok=True)
    path = season_dir / "gw_history.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=GW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(**over) -> dict:
    row = {field: "" for field in GW_FIELDS}
    row.update({"player_id": "1", "web_name": "Raya", "element_type": "1",
                "round": "1", "total_points": "6", "expected_goals": "0.00",
                "value": "56", "selected": "3347153"})
    row.update(over)
    return row


def test_gw_ledger_copies_rows_and_drops_redundant_columns(tmp_path,
                                                           monkeypatch):
    """The durable ledger must carry every player-GW row the collector
    wrote (the whole point is that this data outlives the 90-day artifact)
    while dropping only the documented redundant/metadata columns --
    `element` duplicates player_id, `modified` is FPL's row-version stamp,
    and the team scores already live in fixtures.csv. Everything the
    xG/price/form consumers need (points, xG/xA, value, selected) stays."""
    raw = tmp_path / "raw"
    _write_gw_history(raw, "2026-27", [
        _row(), _row(player_id="2", web_name="Saka", total_points="8"),
    ])
    monkeypatch.setattr(refresh, "RAW_DIR", str(raw))
    monkeypatch.setattr(refresh, "DATA_DIR", str(tmp_path / "out"))

    assert refresh.refresh_gw_ledger() is True

    out = tmp_path / "out" / "gw_ledger" / "2026-27.csv"
    assert out.exists()
    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames

    assert len(rows) == 2, "every player-GW row must survive the copy"
    assert rows[0]["web_name"] == "Raya"
    assert rows[1]["total_points"] == "8"
    for dropped in REDUNDANT:
        assert dropped not in fields, f"{dropped} should not be ledgered"
    # The compacting must not drop anything consumers read.
    for kept in ("player_id", "round", "total_points", "expected_goals",
                 "expected_assists", "value", "selected"):
        assert kept in fields, f"{kept} is needed downstream"


def test_gw_ledger_writes_one_file_per_season_and_keeps_others(tmp_path,
                                                               monkeypatch):
    """A CI checkout holds only the current season, a local run may hold
    several: each season with finished gameweeks gets its own file, and a
    run that sees only one season must NOT delete the others' ledgers."""
    raw = tmp_path / "raw"
    _write_gw_history(raw, "2025-26", [_row(round="38")])
    _write_gw_history(raw, "2026-27", [_row()])
    monkeypatch.setattr(refresh, "RAW_DIR", str(raw))
    out_dir = tmp_path / "out"
    monkeypatch.setattr(refresh, "DATA_DIR", str(out_dir))
    # A season dir with no finished gameweeks writes nothing (and the
    # collector's header-only file must not become an empty ledger).
    _write_gw_history(raw, "2027-28", [])

    assert refresh.refresh_gw_ledger() is True

    ledgers = sorted(p.name for p in (out_dir / "gw_ledger").iterdir())
    assert ledgers == ["2025-26.csv", "2026-27.csv"]

    # Now only the current season is visible (the CI case): the prior
    # season's ledger must still be on disk.
    for season in ("2025-26", "2026-27"):
        (raw / season / "gw_history.csv").unlink()
    assert refresh.refresh_gw_ledger() is False
    assert sorted(p.name for p in (out_dir / "gw_ledger").iterdir()) == [
        "2025-26.csv", "2026-27.csv"]


def test_gw_ledger_honest_noop_without_collected_data(tmp_path, monkeypatch):
    """No season directory at all (before the collector's first run) or a
    season with no finished gameweeks must both answer False and write
    nothing -- never an empty ledger that downstream could mistake for
    'the season has zero rows'."""
    monkeypatch.setattr(refresh, "RAW_DIR", str(tmp_path / "missing"))
    out_dir = tmp_path / "out"
    monkeypatch.setattr(refresh, "DATA_DIR", str(out_dir))

    assert refresh.refresh_gw_ledger() is False
    assert not (out_dir / "gw_ledger").exists()
