"""Data-contract tests (Muse issue #23). Pure functions, synthetic rows."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import contracts  # noqa: E402


def _gw_row(**overrides):
    row = {
        "player_id": 229, "round": 1, "minutes": 90, "total_points": 6,
        "element_type": 3, "bps": 25, "value": 120, "expected_goals": "",
    }
    row.update(overrides)
    return row


def test_valid_gw_history_passes_with_null_report():
    report = contracts.validate_gw_history([_gw_row(), _gw_row(player_id=230, minutes=0, total_points=0)])
    assert report["n_rows"] == 2
    # missing optional stays missing in the report -- never converted to 0
    assert report["missing_counts"]["expected_goals"] == 2
    assert report["null_rates"]["expected_goals"] == 1.0


def test_negative_bps_is_legitimate():
    contracts.validate_gw_history([_gw_row(bps=-23)])


def test_missing_required_value_fails_loudly_with_counts():
    with pytest.raises(contracts.ContractError, match="player_id: 1 missing"):
        contracts.validate_gw_history([_gw_row(player_id="")])


def test_missing_column_fails():
    row = _gw_row()
    del row["minutes"]
    with pytest.raises(contracts.ContractError, match="missing required column"):
        contracts.validate_gw_history([row])


def test_out_of_range_and_non_numeric_fail():
    with pytest.raises(contracts.ContractError, match="minutes: 1 value"):
        contracts.validate_gw_history([_gw_row(minutes=999)])
    with pytest.raises(contracts.ContractError, match="total_points: 1 non-numeric"):
        contracts.validate_gw_history([_gw_row(total_points="six")])


def test_empty_ingest_fails():
    with pytest.raises(contracts.ContractError, match="no rows"):
        contracts.validate_gw_history([])


def test_high_optional_null_rate_warns_not_fails():
    rows = [_gw_row(expected_goals=""), _gw_row(player_id=231, expected_goals="")]
    report = contracts.validate_gw_history(rows)
    assert any("expected_goals" in w for w in report["warnings"])


def test_fixtures_contract():
    good = [{"id": 1, "event": 1, "team_h": 1, "team_a": 2,
             "team_h_difficulty": 2, "team_a_difficulty": 4, "team_h_score": "",
             "team_a_score": ""}]
    report = contracts.validate_fixtures(good)
    assert report["n_rows"] == 1
    with pytest.raises(contracts.ContractError, match="team_h_difficulty"):
        contracts.validate_fixtures([dict(good[0], team_h_difficulty=9)])
