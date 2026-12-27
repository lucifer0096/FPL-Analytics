"""Leak-free live features and predictions for an upcoming FPL gameweek.

The trained xP model (see train.py) is fitted on ``features.parquet`` for
seasons up to 2025-26. This module bridges the gap between that historical
feature pipeline and the live 2026-27+ season captured by this project's own
collector: it appends the committed per-gameweek ledger
(``data/gw_ledger/{season}.csv``) and one stub row per currently-listed player
for the target gameweek, runs the SAME feature builder (so every predictor is
still a lagged/rolling value computed only from prior gameweeks), and scores the
target rows with the trained model.

No outcome from the target gameweek is ever read: the stub rows carry NaN
targets and rolling features use ``shift(1)`` inside features.py. That is what
makes these predictions safe to snapshot before a deadline for the public
scorecard (see src/collector/scorecard.py).

This module is deliberately Streamlit-free so the collector workflow and the
dashboard share exactly the same prediction path.
"""

import os

import numpy as np
import pandas as pd

from features import build_feature_table
from predict import predict_points

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Core outcome/context columns used by features.build_feature_table. Every
# other column (fpl_xP, in_dreamteam, ...) is optional and preserved when
# present; these are the ones the feature builder genuinely reads.
_BASE_COLUMNS = [
    "season", "GW", "player_code", "name", "position", "team", "opponent_team",
    "was_home", "fixture", "total_points", "minutes", "bps", "ict_index",
    "value", "team_h_score", "team_a_score",
]


def _fixtures_by_id(fixtures_df: pd.DataFrame) -> pd.DataFrame:
    if fixtures_df is None or fixtures_df.empty:
        return pd.DataFrame()
    fx = fixtures_df.copy()
    if "id" not in fx.columns:
        return pd.DataFrame()
    for col in ("team_h_difficulty", "team_a_difficulty", "team_h_score", "team_a_score", "event"):
        if col in fx.columns:
            fx[col] = pd.to_numeric(fx[col], errors="coerce")
    return fx


def _target_fixtures(fixtures_df: pd.DataFrame, target_gw: int) -> dict:
    """{team_id: fixture info} for the target gameweek. A team with a double
    gameweek keeps its first fixture (matching one row per player in the
    training data); a blank simply has no entry, leaving fixture_difficulty
    NaN for the model's native missing-value handling rather than inventing a
    fixture."""
    fx = _fixtures_by_id(fixtures_df)
    if fx.empty or "event" not in fx.columns:
        return {}
    gw_fx = fx[fx["event"] == target_gw].copy()
    if gw_fx.empty:
        return {}
    if "kickoff_time" in gw_fx.columns:
        gw_fx = gw_fx.sort_values("kickoff_time")
    by_team = {}
    for _, row in gw_fx.iterrows():
        if pd.isna(row.get("team_h")) or pd.isna(row.get("team_a")):
            continue
        h, a = int(row["team_h"]), int(row["team_a"])
        info_h = {
            "fixture": int(row["id"]),
            "opponent_team_id": a,
            "was_home": True,
            "team_h_difficulty": row.get("team_h_difficulty"),
            "team_a_difficulty": row.get("team_a_difficulty"),
            "kickoff_time": row.get("kickoff_time"),
        }
        info_a = {
            "fixture": int(row["id"]),
            "opponent_team_id": h,
            "was_home": False,
            "team_h_difficulty": row.get("team_h_difficulty"),
            "team_a_difficulty": row.get("team_a_difficulty"),
            "kickoff_time": row.get("kickoff_time"),
        }
        by_team.setdefault(h, info_h)
        by_team.setdefault(a, info_a)
    return by_team


def load_ledger_frame(season: str, bootstrap: dict, fixtures_df: pd.DataFrame,
                      base_dir: str = None) -> pd.DataFrame:
    """Load the committed per-gameweek ledger for one season and normalise it
    to the historical schema features.build_feature_table expects. Returns an
    empty DataFrame when no ledger exists yet for this season."""
    base_dir = base_dir or PROJECT_DIR
    path = os.path.join(base_dir, "data", "gw_ledger", f"{season}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        return df

    elements = bootstrap.get("elements", [])
    code_by_id = {p["id"]: p.get("code") for p in elements}
    team_by_id = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    element_team_by_id = {p["id"]: p.get("team") for p in elements}
    position_by_id = {p["id"]: POSITION_MAP.get(p.get("element_type")) for p in elements}

    df["season"] = season
    df["player_id"] = df["player_id"].astype(int)
    df["player_code"] = df["player_id"].map(code_by_id)
    df["position"] = df["player_id"].map(position_by_id).fillna(
        df.get("element_type", pd.Series(index=df.index, dtype=object)).map(POSITION_MAP)
    )
    df["name"] = df.get("web_name", "")
    df["team"] = df["player_id"].map(element_team_by_id).map(team_by_id)
    df["opponent_team"] = pd.to_numeric(df.get("opponent_team"), errors="coerce").map(team_by_id)
    if "was_home" in df.columns:
        df["was_home"] = df["was_home"].astype(str).str.lower().isin(["true", "1"])
    for col in ("total_points", "minutes", "bps", "ict_index", "value", "fixture"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "GW" not in df.columns and "round" in df.columns:
        df["GW"] = pd.to_numeric(df["round"], errors="coerce")

    fx = _fixtures_by_id(fixtures_df)
    if not fx.empty and "fixture" in df.columns:
        score_by_fixture = fx.drop_duplicates(subset=["id"]).set_index("id")[
            [c for c in ("team_h_score", "team_a_score") if c in fx.columns]
        ]
        for col in ("team_h_score", "team_a_score"):
            if col in score_by_fixture.columns:
                df[col] = pd.to_numeric(df["fixture"], errors="coerce").map(score_by_fixture[col])
            else:
                df[col] = np.nan
    else:
        df["team_h_score"] = np.nan
        df["team_a_score"] = np.nan

    return df


def _stub_rows(bootstrap: dict, team_id_to_name: dict, target_gw: int,
               season: str, target_fixtures: dict, columns: list) -> pd.DataFrame:
    rows = []
    for element in bootstrap.get("elements", []):
        team_id = element.get("team")
        fx = target_fixtures.get(team_id)
        row = {col: np.nan for col in columns}
        row.update({
            "season": season,
            "GW": target_gw,
            "player_id": element["id"],
            "player_code": element.get("code"),
            "name": f"{element.get('first_name', '')} {element.get('second_name', '')}".strip(),
            "position": POSITION_MAP.get(element.get("element_type")),
            "team": team_id_to_name.get(team_id),
            "value": element.get("now_cost"),
            "was_home": fx["was_home"] if fx else np.nan,
            "fixture": fx["fixture"] if fx else np.nan,
            "opponent_team": team_id_to_name.get(fx["opponent_team_id"]) if fx else None,
            "fixture_difficulty": (
                fx["team_h_difficulty"] if fx and fx["was_home"] else
                (fx["team_a_difficulty"] if fx else np.nan)
            ),
            "ep_next_snapshot": dangling_float(element.get("ep_next")),
            "selected_by_percent_snapshot": dangling_float(element.get("selected_by_percent")),
            "_is_target": True,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def dangling_float(value):
    try:
        if value is None:
            return np.nan
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def build_target_features(
    bootstrap: dict,
    fixtures_df: pd.DataFrame,
    history_df: pd.DataFrame,
    live_df: pd.DataFrame,
    season: str,
    target_gw: int,
    career_counts: pd.Series = None,
) -> pd.DataFrame:
    """Feature rows for every currently-listed player in ``target_gw``.

    ``history_df`` should be recent prior-season rows (2025-26 is enough for
    every rolling window <= 5, plus team form); ``live_df`` is this season's
    completed ledger rows. Passing full history is unnecessary and slower,
    but works too.
    """
    team_id_to_name = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    target_fixtures = _target_fixtures(fixtures_df, target_gw)

    # Derived feature columns are rebuilt from the raw rows below; drop any
    # pre-existing copies (e.g. if a caller passed data/processed/features.parquet)
    # so the feature builder's merges don't create _x/_y duplicate columns.
    derived_prefixes = (
        "total_points_avg_last_", "minutes_avg_last_", "bps_avg_last_",
        "ict_index_avg_last_", "team_form_", "opponent_form_",
    )
    derived_exact = {
        "career_gw_count", "season_gw_count", "started_last_gw",
        "minutes_last_gw", "fixture_difficulty", "new_player_baseline",
    }

    def _raw_only(frame):
        drop = [
            c for c in frame.columns
            if c in derived_exact or any(c.startswith(p) for p in derived_prefixes)
        ]
        return frame.drop(columns=drop) if drop else frame

    raw_history = _raw_only(history_df) if history_df is not None and not history_df.empty else None
    columns = list(raw_history.columns) if raw_history is not None else list(_BASE_COLUMNS)
    for col in _BASE_COLUMNS + [
        "ep_next_snapshot", "selected_by_percent_snapshot", "player_id",
    ]:
        if col not in columns:
            columns.append(col)

    frames = []
    if raw_history is not None:
        hist = raw_history.copy()
        hist["_is_target"] = False
        frames.append(hist)
    if live_df is not None and not live_df.empty:
        live = _raw_only(live_df.copy())
        # Only gameweeks strictly before the target are known at prediction
        # time. This keeps the rolling features leak-free even if a caller
        # passes a ledger containing rows from the target/later gameweeks.
        if "GW" in live.columns:
            live = live[pd.to_numeric(live["GW"], errors="coerce") < target_gw]
        live["_is_target"] = False
        frames.append(live)
    frames.append(_stub_rows(
        bootstrap, team_id_to_name, target_gw, season, target_fixtures, columns
    ))
    combined = pd.concat(frames, ignore_index=True, sort=False)
    # Ensure every required feature column exists even if a caller supplied a
    # minimal fixture-only history frame (tests).
    for col in ["total_points", "minutes", "bps", "ict_index", "value",
                "team_h_score", "team_a_score", "fixture", "was_home"]:
        if col not in combined.columns:
            combined[col] = np.nan

    featured = build_feature_table(combined, live_fixtures=fixtures_df)
    target = featured[featured["_is_target"]].copy()
    if target.empty:
        return target

    # FPL fixture difficulty for the target season comes from the committed
    # live fixtures frame; make sure was_home/fixture difficulty are numeric.
    target["fixture_difficulty"] = pd.to_numeric(
        target.get("fixture_difficulty"), errors="coerce"
    )
    if career_counts is not None:
        prior_counts = target["player_code"].map(career_counts).fillna(0)
        season_counts = (
            (live_df.groupby("player_code").size() if live_df is not None and not live_df.empty
             else pd.Series(dtype=float))
            .reindex(target["player_code"].to_numpy()).fillna(0).values
        )
        target["career_gw_count"] = prior_counts.to_numpy() + season_counts
    target["naive_baseline"] = target["total_points_avg_last_5"].fillna(0).clip(lower=0)
    return target


def predict_upcoming_gameweek(
    bootstrap: dict,
    fixtures_df: pd.DataFrame,
    history_df: pd.DataFrame,
    live_df: pd.DataFrame,
    season: str,
    target_gw: int,
    model,
    career_counts: pd.Series = None,
) -> pd.DataFrame:
    """Score every currently-listed player for ``target_gw`` with the trained
    model. Returns player_id/name/position/team/cost/predicted_points plus the
    naive baseline and the FPL ep_next captured at snapshot time."""
    target = build_target_features(
        bootstrap, fixtures_df, history_df, live_df, season, target_gw,
        career_counts=career_counts,
    )
    cols = ["player_id", "name", "position", "team", "cost", "predicted_points",
            "naive_baseline", "fpl_ep_next", "fixture_difficulty", "was_home", "opponent_team"]
    if target.empty:
        return pd.DataFrame(columns=cols)

    values = predict_points(target, model)
    out = pd.DataFrame({
        "player_id": target["player_id"].astype(int).to_numpy(),
        "name": target["name"].to_numpy(),
        "position": target["position"].to_numpy(),
        "team": target["team"].to_numpy(),
        "cost": (pd.to_numeric(target["value"], errors="coerce") / 10.0).to_numpy(),
        "predicted_points": values,
        "naive_baseline": target["naive_baseline"].to_numpy(),
        "fpl_ep_next": pd.to_numeric(target.get("ep_next_snapshot"), errors="coerce").to_numpy(),
        "fixture_difficulty": pd.to_numeric(target.get("fixture_difficulty"), errors="coerce").to_numpy(),
        "was_home": target.get("was_home").to_numpy(),
        "opponent_team": target.get("opponent_team").to_numpy(),
    })
    return out.drop_duplicates(subset="player_id").reset_index(drop=True)
