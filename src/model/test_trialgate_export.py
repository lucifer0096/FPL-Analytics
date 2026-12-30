"""Offline unit tests for the TrialGate export helpers (Muse issue #19).

The full GW1-16 regeneration is exercised by running the script; these tests
only cover the anonymization helper and export shape invariants that do not
need a walk-forward run.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trialgate_export  # noqa: E402


def test_anonymize_is_stable_and_hides_raw_id():
    anon = trialgate_export.anonymize_player_id(229)
    assert anon == trialgate_export.anonymize_player_id(229)
    assert anon != "229"
    assert len(anon) == 16
    assert all(c in "0123456789abcdef" for c in anon)
    assert trialgate_export.anonymize_player_id(230) != anon


def test_export_columns_constant():
    assert trialgate_export.EXPORT_COLUMNS == [
        "player_id",
        "gameweek",
        "prediction",
        "actual",
        "baseline",
        "minutes",
        "played",
    ]
