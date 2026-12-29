"""Capture a pre-deadline snapshot for the next gameweek (Muse issue #16).

Wires the leak-free live prediction path to the write-once snapshot capture:

1. Load the committed bootstrap (``data/dashboard_bootstrap.json``) and find
   the next (not finished) gameweek, its deadline, and the season label.
2. Load the season's committed ledger frame (``data/gw_ledger/{season}.csv``
   via ``live_predict.load_ledger_frame``) and the live fixtures
   (``data/raw/{season}/fixtures.csv``).
3. Score every currently-listed player for the target gameweek with the
   trained single-stage xP model via
   ``live_predict.predict_upcoming_gameweek`` (target-gameweek rows are stub
   rows; no target-gameweek outcome is ever read).
4. Persist the predictions with ``scorecard.capture_pre_deadline_snapshot``,
   which refuses to write once the gameweek deadline has passed and never
   overwrites an existing snapshot.

The ledger frame is passed as the history frame: every ledger row is from a
gameweek strictly before the target, so the target's lagged/rolling features
are computed from completed gameweeks only. (Using the historical parquet as
history was tried, but rebuilding its fixture-difficulty features requires the
VAASTAV data root, which is not available here; the current season's ledger
already covers every rolling window <= 5 for a late target gameweek.)

This module is deliberately Streamlit-free so the collector workflow and the
dashboard share the same prediction and capture path.
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import live_predict  # noqa: E402
from predict import load_model  # noqa: E402
import scorecard  # noqa: E402


def default_base_dir() -> str:
    return os.path.abspath(os.path.join(_HERE, "..", ".."))


def load_bootstrap(base_dir: str = None) -> dict:
    path = os.path.join(base_dir or default_base_dir(), "data", "dashboard_bootstrap.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def next_event(bootstrap: dict) -> dict | None:
    """The next not-finished event (is_next, else is_current)."""
    for event in bootstrap.get("events", []):
        if event.get("is_next"):
            return event
    for event in bootstrap.get("events", []):
        if event.get("is_current"):
            return event
    return None


def season_label(bootstrap: dict) -> str:
    events = bootstrap.get("events", [])
    if not events:
        return "2026-27"
    year = int(str(events[0].get("deadline_time", ""))[:4])
    return f"{year}-{str(year + 1)[2:]}"


def load_fixtures(base_dir: str, season: str):
    path = os.path.join(base_dir, "data", "raw", season, "fixtures.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def build_target_predictions(bootstrap: dict, fixtures_df, live_df, season: str,
                               target_gw: int, model):
    """Score every currently-listed player for ``target_gw``.

    ``live_df`` is the season's ledger frame (all rows are from gameweeks
    before the target, so they are safe history for the target's lagged
    features)."""
    return live_predict.predict_upcoming_gameweek(
        bootstrap, fixtures_df, live_df, pd.DataFrame(), season, target_gw,
        model,
    )


def predictions_to_records(pred_df):
    """Map the prediction frame to the record shape
    ``scorecard.capture_pre_deadline_snapshot`` expects."""
    if pred_df is None or pred_df.empty:
        return []
    cols = ["player_id", "name", "position", "team", "predicted_points",
            "naive_baseline", "fpl_ep_next"]
    records = []
    for _, row in pred_df[cols].iterrows():
        records.append({
            "player_id": int(row["player_id"]),
            "name": row["name"],
            "position": row["position"],
            "team": row["team"],
            "predicted_points": float(row["predicted_points"])
            if pd.notna(row["predicted_points"]) else None,
            "naive_baseline": float(row["naive_baseline"])
            if pd.notna(row["naive_baseline"]) else None,
            "fpl_ep_next": float(row["fpl_ep_next"])
            if pd.notna(row["fpl_ep_next"]) else None,
        })
    return records


def capture_next_gw_snapshot(base_dir: str = None,
                             snapshots_dir: str = None,
                             captured_at: str = None) -> tuple[bool, str | None]:
    """Capture the next gameweek's pre-deadline snapshot.

    Returns ``(written, path_or_reason)`` from
    ``scorecard.capture_pre_deadline_snapshot`` (write-once, deadline-guarded).
    """
    base_dir = base_dir or default_base_dir()
    bootstrap = load_bootstrap(base_dir)
    event = next_event(bootstrap)
    if event is None:
        return False, "no next gameweek found in bootstrap"
    season = season_label(bootstrap)
    target_gw = int(event["id"])
    deadline_time = event["deadline_time"]

    fixtures_df = load_fixtures(base_dir, season)
    if fixtures_df is None or fixtures_df.empty:
        return False, f"fixtures not found for season {season}"

    live_df = live_predict.load_ledger_frame(season, bootstrap, fixtures_df)
    model = load_model(os.path.join(base_dir, "models", "xp_model_single_stage.txt"))
    pred_df = build_target_predictions(
        bootstrap, fixtures_df, live_df, season, target_gw, model,
    )
    records = predictions_to_records(pred_df)
    if not records:
        return False, "no prediction rows produced for the target gameweek"

    written, path_or_reason = scorecard.capture_pre_deadline_snapshot(
        season,
        target_gw,
        deadline_time,
        records,
        captured_at=captured_at,
        snapshots_dir=snapshots_dir,
    )
    return written, path_or_reason


if __name__ == "__main__":
    written, path = capture_next_gw_snapshot()
    print("written:", written)
    print("path:", path)
