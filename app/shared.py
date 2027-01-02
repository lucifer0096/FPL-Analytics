"""Shared data-loading, pool-building, and rendering helpers for every page
of the FPL Analytics dashboard (app.py = Home/live page, pages/ = the
Historical & Model page). Split out so both pages import the SAME functions
rather than each carrying its own copy -- a fix applied in one place (a new
fallback path, a rendering bug) automatically covers every page.

No st.set_page_config, CSS injection, or top-level st.markdown/st.tabs calls
belong here -- those are page-specific (set_page_config in particular can
only be called once per page, and must be the first Streamlit call on that
page)."""

import glob
import json
import os
import sys
from datetime import datetime, timezone

import lightgbm as lgb
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src", "model"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src", "collector"))

from optimizer import MAX_FREE_TRANSFERS_BANKED
# optimize_squad/optimize_transfers/POSITION_REQUIREMENTS are RE-EXPORTED on
# purpose: app/app.py and app/pages/1_Historical_and_Model.py import the
# optimizer's entry points through shared.py (which owns the src/ path
# bootstrap). They look unused from in here -- deleting them as F401 breaks
# both pages with an ImportError at startup. Guarded by
# app/test_app_offline.py's shared-reexport contract test.
from optimizer import POSITION_REQUIREMENTS, optimize_squad, optimize_transfers  # noqa: F401
from predict import load_model, predict_points
from train import FEATURE_COLUMNS
import fpl_api

FEATURES_PATH = os.path.join(PROJECT_DIR, "data", "processed", "features.parquet")
HISTORICAL_PATH = os.path.join(PROJECT_DIR, "data", "processed", "historical_gw.parquet")
MANAGER_ENTRY_ID = 1132016

# Streamlit session_state is purely in-memory -- a browser refresh (or the
# server restarting) wipes it entirely, silently discarding a manually-typed
# 15-man squad with no way to recover it. Persisting just the player-id list
# to a small local file lets it survive a refresh; re-picking on a genuinely
# different machine/session is still expected.
MANUAL_SQUAD_SAVE_PATH = os.path.join(PROJECT_DIR, "data", "manual_squad.json")
_DATA_SOURCE_STATUS = {}
_DATA_SOURCE_HISTORY = []


def _record_data_source(name: str, source: str) -> None:
    status = {
        "source": source,
        "updated_at": datetime.now(timezone.utc),
    }
    if _DATA_SOURCE_STATUS.get(name, {}).get("source") != source:
        _DATA_SOURCE_HISTORY.append({"name": name, **status})
        del _DATA_SOURCE_HISTORY[:-12]
    _DATA_SOURCE_STATUS[name] = status


def data_source_status() -> dict:
    """Return the latest live/fallback source status for dashboard observability."""
    return {name: dict(status) for name, status in _DATA_SOURCE_STATUS.items()}


def refresh_live_data() -> None:
    """Discard the live API caches without touching session or model state."""
    _load_bootstrap.clear()
    _load_fixtures_df.clear()
    _DATA_SOURCE_STATUS.clear()
    _DATA_SOURCE_HISTORY.clear()


def render_data_status() -> None:
    """Render a compact, actionable freshness summary for primary live data."""
    statuses = data_source_status()
    tracked = (("bootstrap", "Players & prices"), ("fixtures", "Fixtures"), ("squad", "Squad"), ("standings", "Standings"))
    entries = [(label, statuses[name]) for name, label in tracked if name in statuses]
    if not entries:
        return

    fallback_active = any("fallback" in status["source"].lower() for _, status in entries)
    now = datetime.now(timezone.utc)
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            with st.container(horizontal=True):
                for label, status in entries:
                    age_seconds = max(0, int((now - status["updated_at"]).total_seconds()))
                    age_label = f"{age_seconds}s ago" if age_seconds < 60 else f"{age_seconds // 60}m ago"
                    is_fallback = "fallback" in status["source"].lower()
                    st.badge(
                        f"{label}: {'Fallback' if is_fallback else 'Live'} · {age_label}",
                        icon=":material/warning:" if is_fallback else ":material/check_circle:",
                        color="orange" if is_fallback else "green",
                    )
            if fallback_active and st.button("Refresh data", icon=":material/refresh:", key="refresh_live_data"):
                refresh_live_data()
                st.rerun()
        if fallback_active:
            st.caption("FPL API unavailable for one or more sources. Showing the latest local fallback where available.")
        with st.expander("Data refresh history"):
            for label, status in entries:
                timestamp = status["updated_at"].strftime("%d %b, %H:%M:%S UTC")
                st.caption(f"{label}: {status['source']} · last checked {timestamp}")
            if _DATA_SOURCE_HISTORY:
                st.caption("Recent source changes")
                for event in reversed(_DATA_SOURCE_HISTORY):
                    timestamp = event["updated_at"].strftime("%d %b, %H:%M:%S UTC")
                    st.caption(f"{event['name'].title()}: {event['source']} · {timestamp}")


def _load_saved_manual_squad_ids() -> list:
    if os.path.exists(MANUAL_SQUAD_SAVE_PATH):
        with open(MANUAL_SQUAD_SAVE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_manual_squad_ids(player_ids: list) -> None:
    with open(MANUAL_SQUAD_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(player_ids), f)

SEASON_ORDER = [
    "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
]


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PATH)


@st.cache_resource
def _get_xp_model():
    """Cached across reruns (st.cache_resource, not cache_data -- this holds a
    live LightGBM Booster object, not a serializable value). Returns None if
    the model file isn't present (e.g. a fresh clone before running train.py),
    so callers can fall back to the naive rolling-average estimate instead of
    crashing the whole dashboard."""
    try:
        return load_model()
    except lgb.basic.LightGBMError:
        return None


def gw_pool(df: pd.DataFrame, season: str, gw: int) -> pd.DataFrame:
    """Build an optimizer-ready player pool for one (season, GW). predicted_points
    comes from the trained single-stage xP model (incorporates fixture_difficulty,
    opponent/team form, recent minutes/form -- see train.py's FEATURE_COLUMNS),
    falling back to the player's own rolling-5 average only if no trained model
    file is present.

    in_dreamteam (FPL's own official "Team of the Week" flag) is carried
    through when present -- only true for gameweeks this project's own
    collector captured live (see load_live.py); vaastav's historical seasons
    never have this column at all, so it's simply absent there, not False for
    every player (that would misrepresent "no data" as "not selected")."""
    sub = df[(df["season"] == season) & (df["GW"] == gw)].copy()
    sub["player_id"] = sub["player_code"]
    sub["cost"] = sub["value"] / 10.0

    model = _get_xp_model()
    if model is not None and set(FEATURE_COLUMNS).issubset(sub.columns):
        sub["predicted_points"] = predict_points(sub, model)
    else:
        sub["predicted_points"] = sub["total_points_avg_last_5"].fillna(0).clip(lower=0)

    cols = ["player_id", "name", "position", "team", "cost", "predicted_points"]
    if "in_dreamteam" in sub.columns:
        cols.append("in_dreamteam")

    return sub.drop_duplicates(subset="player_id")[cols]


MIN_GAMES_FOR_SEASON_RATE = 5  # below this, points-per-game is too noisy to trust as a DISPLAYED rate (a single big haul would otherwise look like a huge per-game rate) -- doesn't affect selection, which ranks by total points regardless of appearances


def min_games_for_window(gw_start: int, gw_end: int) -> int:
    """Scale the minimum-appearances floor to the window size -- MIN_GAMES_FOR_SEASON_RATE
    (5, out of a ~38-week season) only makes sense across a full season. A
    single-gameweek window can have at most 1 appearance, so demanding 5 there
    would exclude every player. Scaled proportionally (min 1 game), same
    "needs a few real appearances to trust the rate" reasoning, just for a
    shorter window."""
    n_gws = max(gw_end - gw_start + 1, 1)
    return max(round(MIN_GAMES_FOR_SEASON_RATE * n_gws / 38), 1)


@st.cache_data
def season_pool(df: pd.DataFrame, season: str, gw_start: int = None, gw_end: int = None) -> pd.DataFrame:
    """Build a 'Team of the Season' (or 'Team of the Week(s)', if gw_start/gw_end
    narrow it to a window) player pool for an ALREADY-COMPLETED season/window --
    this is a look-back at who actually performed best, not a prediction, so it
    uses each player's real total_points and appearances across the gameweeks
    in question, not a rolling window or the xP model (which exist to estimate
    an UNKNOWN future gameweek; there's nothing unknown here).

    predicted_points (what the optimizer actually selects on) is the player's
    real TOTAL points across the window, not a rate -- ranking by a per-game/
    per-90 rate instead would let a player with a great rate over just 5-6
    appearances outrank someone who played 35 games and produced 200+ points,
    which isn't what "who actually performed best for a squad this season"
    means. total_points_sum's own presence with no games-played floor makes
    that impossible: a player who only played 1 game and scored big still only
    contributes that 1 game's points to the squad total, same as reality.

    points_per_game is still computed and returned as a separate, DISPLAY-ONLY
    column -- matches FPL's OWN published `points_per_game` field exactly
    (checked directly against bootstrap-static): total_points / appearances,
    where an "appearance" is any gameweek with minutes > 0 -- NOT minutes
    played (FPL doesn't publish a points-per-90 stat anywhere; a 3-minute
    cameo and a full 90 both count as one game here, same as FPL's own number
    does). Only null for players below the window's appearance floor (see
    min_games_for_window) -- too small a sample makes the RATE unreliable
    (e.g. one big haul off the bench would otherwise look like a huge
    points-per-game rate), even though it doesn't affect selection."""
    sub = df[df["season"] == season].copy()
    if gw_start is not None:
        sub = sub[(sub["GW"] >= gw_start) & (sub["GW"] <= gw_end)]
    last_gw = sub["GW"].max()
    min_games = min_games_for_window(gw_start or 1, gw_end or last_gw)

    sub["_appeared"] = sub["minutes"] > 0
    totals = sub.groupby("player_code").agg(
        total_points_sum=("total_points", "sum"),
        games_played=("_appeared", "sum"),
    )
    totals["points_per_game"] = (totals["total_points_sum"] / totals["games_played"]).where(
        totals["games_played"] >= min_games
    )

    latest = (
        sub[sub["GW"] == last_gw]
        .drop_duplicates(subset="player_code")
        .set_index("player_code")[["name", "position", "team", "value"]]
    )

    merged = totals.join(latest, how="inner").reset_index()
    merged["player_id"] = merged["player_code"]
    merged["cost"] = merged["value"] / 10.0
    merged["predicted_points"] = merged["total_points_sum"]

    return merged[
        ["player_id", "name", "position", "team", "cost", "predicted_points",
         "total_points_sum", "games_played", "points_per_game"]
    ]


@st.cache_data
def season_insights(df: pd.DataFrame, season: str) -> dict:
    """Real, verifiable analytics for one completed (or completing) season --
    not a squad-building tool, just "what actually happened." Distinct from
    season_pool(), which exists to feed the optimizer a ranked player pool;
    this returns several small, human-readable tables for direct display.

    Every number here is a real historical fact (sums/means of actual
    per-gameweek total_points, minutes, value), not a prediction -- no model,
    no rolling window, since the season in question has (mostly) already
    happened.

    Returns a dict with:
      - top_scorers: top 10 by total points (any minutes played)
      - best_value: top 10 by points-per-£m spent (>=450 minutes, so a cheap
        bench player with one big haul doesn't dominate on a tiny sample --
        same floor reasoning as season_pool's min_games_for_window)
      - position_leaders: {position: top scorer in that position}
      - biggest_price_risers: top 10 by (final gameweek value - first
        gameweek value) that season -- a real signal of who the market
        judged to be performing well as the season went on."""
    sub = df[df["season"] == season].copy()
    last_gw = sub["GW"].max()

    totals = sub.groupby("player_code").agg(
        name=("name", "last"), position=("position", "last"), team=("team", "last"),
        total_points=("total_points", "sum"), minutes=("minutes", "sum"),
    )
    latest_value = (
        sub[sub["GW"] == last_gw].drop_duplicates("player_code")
        .set_index("player_code")["value"]
    )
    # A player's TRUE season-start price is their value at their own FIRST
    # gameweek that season, not literally GW1 -- checked directly: 151
    # players in 2025-26 have no GW1 row at all (mid-season signings,
    # promoted-team players not yet in the dataset that early, etc.), so
    # using a fixed GW1 lookup would leave them with a NaN/undefined "start
    # price" rather than their own real starting point. sort_values +
    # drop_duplicates(keep="first") picks each player's own earliest row.
    first_value = (
        sub.sort_values("GW").drop_duplicates("player_code", keep="first")
        .set_index("player_code")["value"]
    )
    totals["cost"] = latest_value / 10.0
    totals["start_cost"] = first_value / 10.0
    totals["price_rise"] = totals["cost"] - totals["start_cost"]

    top_scorers = totals.sort_values("total_points", ascending=False).head(10)

    MIN_MINUTES_FOR_VALUE = 450  # ~5 full matches -- same floor reasoning as MIN_GAMES_FOR_SEASON_RATE, a cheap player with one big haul in limited minutes shouldn't dominate a per-£m ranking
    valued = totals[totals["minutes"] >= MIN_MINUTES_FOR_VALUE].copy()
    valued["pts_per_million"] = valued["total_points"] / valued["cost"]
    best_value = valued.sort_values("pts_per_million", ascending=False).head(10)

    position_leaders = {
        pos: totals[totals["position"] == pos].sort_values("total_points", ascending=False).head(3)
        for pos in ["GK", "DEF", "MID", "FWD"]
    }

    biggest_risers = totals[totals["minutes"] >= MIN_MINUTES_FOR_VALUE].sort_values("price_rise", ascending=False).head(10)

    return {
        "top_scorers": top_scorers,
        "best_value": best_value,
        "position_leaders": position_leaders,
        "biggest_price_risers": biggest_risers,
    }

@st.cache_data(ttl=60)
def preseason_pool(_features_df: pd.DataFrame, prior_season: str = "2025-26") -> pd.DataFrame:
    """Build a 2026-27 player pool: each player's LIVE current price (this
    season's actual cost, pulled from the latest collector snapshot) paired
    with predicted_points -- a REAL-WEIGHTED BLEND of last season's closing
    form and this season's own real points_per_game, not last season alone.

    Real bug reported live, fixed here: with predicted_points 100% last-
    season data, the optimizer had no way to see a player's actual real
    2026-27 performance at all -- a player who'd just had a real Team of
    the Week gameweek could show LOWER predicted_points than one who'd
    just sat scoreless on a bench, purely because last season's numbers
    said otherwise. Confirmed directly: João Pedro (real Dream Team pick,
    GW1) had a lower predicted_points (2.0, from last season) than Pedro
    Porro (4.6, also last season) despite Porro's real 2026-27 form
    already showing 0 minutes -- the pool literally couldn't see the
    difference.

    Fixed with a real weight that shifts toward THIS season as more of it
    exists: weight_this_season = min(current_gw / 6, 1.0) -- 0% at GW1
    (last season's larger, more reliable sample dominates; this season's 1
    real gameweek alone is too noisy to trust on its own), ramping linearly
    to 100% by GW6 (a real, meaningfully larger this-season sample by
    then). Not an instant full switch to this-season-only, since a single
    real gameweek is genuinely less reliable evidence than a full prior
    season's closing form -- but not permanently ignoring this season's
    real performance either, which was the actual bug. This-season's own
    signal is FPL's real `points_per_game` (their own real cumulative
    this-season average, the direct analog of prior_season's closing
    rolling-5 average -- not `form`, a shorter, noisier rolling window,
    or `ep_next`, which is FPL's own forward-looking estimate rather than
    a real backward-looking performance record).

    Joined on player_code (the stable cross-season id -- see
    load_historical.py), NOT element (resets every season).

    Players present in the live pool with no prior_season record at all (new
    signings from outside the league, promoted-team players with no top-flight
    history) fall back to 100% this-season weight once any real 2026-27 data
    exists for them (there's no prior-season number to blend with), or 0
    otherwise -- same honest treatment as new_player_baseline's fallback for
    genuinely unknown players, just without that feature's league-wide
    price-band averaging here (a simpler stand-in, since this is a demo
    view, not a training feature).

    Deliberately NOT run through the trained xP model (unlike gw_pool) --
    fixture_difficulty is a real, published-ahead-of-kickoff feature for a
    given match (see features.py), but there IS no 2026-27 fixture list here
    yet, so there's nothing genuine to feed the model for it. Feeding it a
    placeholder (e.g. last season's fixture) would look like a real prediction
    while actually being fabricated -- the honest rolling-average estimate is
    preferable to a model output built on an invented input."""
    prior = _features_df[_features_df["season"] == prior_season].copy()
    last_gw = prior["GW"].max()
    closing_form = (
        prior[prior["GW"] == last_gw]
        .drop_duplicates(subset="player_code")
        .set_index("player_code")["total_points_avg_last_5"]
    )

    raw = _load_bootstrap()
    team_by_id = {team["id"]: team["name"] for team in raw["teams"]}
    live = pd.DataFrame([
        {
            "player_id": player["id"],
            "name": f"{player['first_name']} {player['second_name']}",
            "position": _POSITION_MAP_APP[player["element_type"]],
            "team": team_by_id.get(player["team"]),
            "cost": player["now_cost"] / 10.0,
        }
        for player in raw["elements"]
    ])
    # FPL's raw numeric player id resets every season, so map it to the stable
    # code field before joining prior-season form.
    code_by_id = {p["id"]: p["code"] for p in raw["elements"]}
    live["player_code"] = live["player_id"].map(code_by_id)

    last_season_points = live["player_code"].map(closing_form).fillna(0).clip(lower=0)

    ppg_by_id = {p["id"]: float(p.get("points_per_game") or 0) for p in raw["elements"]}
    this_season_points = live["player_id"].map(ppg_by_id).fillna(0).clip(lower=0)

    current_events = [e["id"] for e in raw["events"] if e.get("is_current")]
    current_gw = current_events[0] if current_events else 1
    weight_this_season = min(current_gw / 6.0, 1.0)

    has_prior = live["player_code"].isin(closing_form.index)
    live["predicted_points"] = (
        this_season_points * weight_this_season + last_season_points * (1 - weight_this_season)
    )
    # A player with no prior-season record at all (new signing/promoted-
    # team player) has nothing real to blend with -- use this season's
    # real number alone once any exists, rather than diluting it toward 0
    # with a nonexistent "prior season" component.
    live.loc[~has_prior, "predicted_points"] = this_season_points[~has_prior]

    # Real, current availability -- FPL's own status/news/chance-of-playing
    # fields (verified live: e.g. Saliba genuinely flagged 'i' with a real
    # "Back injury - Unknown return date" news string right now). Used to
    # gate transfer suggestions on actual injury/suspension/doubt, not just a
    # predicted-points gap, which stale pre-season form can't reliably
    # signal on its own -- see optimize_transfers' usage of this column.
    status_by_id = {p["id"]: p.get("status") for p in raw["elements"]}
    news_by_id = {p["id"]: p.get("news") for p in raw["elements"]}
    chance_by_id = {p["id"]: p.get("chance_of_playing_next_round") for p in raw["elements"]}
    live["status"] = live["player_id"].map(status_by_id)
    live["news"] = live["player_id"].map(news_by_id)
    live["chance_of_playing_next_round"] = live["player_id"].map(chance_by_id)

    return live[[
        "player_id", "name", "position", "team", "cost", "predicted_points", "player_code",
        "status", "news", "chance_of_playing_next_round",
    ]]


@st.cache_data
def load_model_metrics() -> dict:
    """Real validation metrics from the last train.py run, read from
    models/metrics.json -- NOT hardcoded numbers. train.py writes this file
    itself each time it runs, so retraining (e.g. once live 2026-27 data joins
    the training set) automatically keeps this tab honest without anyone
    needing to remember to hand-edit numbers here too. Returns None if
    train.py has never been run in this environment."""
    path = os.path.join(PROJECT_DIR, "models", "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_DASHBOARD_ENTRY_HISTORY_FALLBACK = os.path.join(PROJECT_DIR, "data", "dashboard_entry_history.json")


def _find_entry_history_path(entry_id: int) -> str:
    """Most recent data/raw/{season}/entry/{entry_id}/history.json the collector
    has written -- checks every season folder (not just the latest), since a
    manager's PAST-season totals (what this tab shows) don't change once a
    season ends, so whichever collector run captured them is still valid.

    data/raw/ is entirely gitignored (see .gitignore's note on personal
    manager data), so a fresh deploy (Streamlit Cloud) has nothing here --
    same problem as load_latest_prices()'s bootstrap fallback. Falls back to
    data/dashboard_entry_history.json, a single deliberately-committed,
    non-timestamped copy of this manager's real history -- not a new privacy
    decision, since this exact data is already published on the public
    manager-history GitHub Pages page linked throughout this app; this is
    just giving the dashboard tab the same data that page already has.
    Refreshed automatically by the scheduled collector workflow (see
    .github/workflows/weekly-collector.yml) -- never more than a day stale
    while that workflow keeps running."""
    pattern = os.path.join(PROJECT_DIR, "data", "raw", "*", "entry", str(entry_id), "history.json")
    paths = sorted(glob.glob(pattern))
    if paths:
        return paths[-1]
    if os.path.exists(_DASHBOARD_ENTRY_HISTORY_FALLBACK):
        return _DASHBOARD_ENTRY_HISTORY_FALLBACK
    return None


@st.cache_data(ttl=60)
def _load_entry_history(entry_id: int) -> dict:
    """Live-first replacement for reading _find_entry_history_path() as a
    file: calls the real FPL API directly (fpl_api.get_entry_history(), the
    same endpoint the collector uses) so the CURRENT season's gameweek-by-
    gameweek progress (points, rank, bench points, etc.) is genuinely live
    (60s ttl) rather than a once-a-day batch snapshot -- this is what makes
    My Squad's "2026-27 progress" section update live during/after a match
    instead of waiting on the next scheduled collector run.

    Falls back to _find_entry_history_path()'s file (local data/raw/
    snapshot, then the committed data/dashboard_entry_history.json) if the
    live call fails. Returns an empty dict (not an exception) if neither is
    available -- callers already treat that as "nothing collected yet.\""""
    try:
        return fpl_api.get_entry_history(entry_id)
    except Exception:
        pass
    path = _find_entry_history_path(entry_id)
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_DASHBOARD_ENTRY_INFO_FALLBACK = os.path.join(PROJECT_DIR, "data", "dashboard_entry_info.json")


@st.cache_data(ttl=60)
def load_manager_name(entry_id: int) -> str:
    """This manager's real name (player_first_name + player_last_name).
    Tries the real FPL API directly first (fpl_api.get_entry()) so this
    stays live rather than a batch snapshot -- falls back to the bare
    numeric entry_id if unavailable, rather than failing the whole tab,
    since a name is a display nicety, not something the rest of this tab
    depends on. Falls back, in order, to the collector's saved
    entry/{id}/info.json, then the committed data/dashboard_entry_info.json
    if the live call fails."""
    try:
        info = fpl_api.get_entry(entry_id)
        first, last = info.get("player_first_name"), info.get("player_last_name")
        if first and last:
            return f"{first} {last}"
    except Exception:
        pass
    pattern = os.path.join(PROJECT_DIR, "data", "raw", "*", "entry", str(entry_id), "info.json")
    paths = sorted(glob.glob(pattern))
    path = paths[-1] if paths else (
        _DASHBOARD_ENTRY_INFO_FALLBACK if os.path.exists(_DASHBOARD_ENTRY_INFO_FALLBACK) else None
    )
    if path is None:
        return str(entry_id)
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    first, last = info.get("player_first_name"), info.get("player_last_name")
    if first and last:
        return f"{first} {last}"
    return str(entry_id)


@st.cache_data(ttl=60)
def load_manager_history(entry_id: int) -> pd.DataFrame:
    """Real season-by-season totals for one manager -- NOT a hardcoded
    table. Reads via _load_entry_history() (live API first, file fallback).
    Returns an empty DataFrame (not an error) if nothing's available for
    this entry, which is an expected state (FPL_ENTRY_ID is optional -- see
    snapshot.py), not a bug to raise on."""
    history = _load_entry_history(entry_id)
    if not history:
        return pd.DataFrame(columns=["season", "points", "rank", "top_pct"])

    past = history.get("past", [])
    df = pd.DataFrame([
        {
            "season": s["season_name"],
            "points": s["total_points"],
            "rank": s["rank"],
            "top_pct": int(s["rank_percentage"]),
        }
        for s in past
    ])
    return df


@st.cache_data(ttl=60)
def load_current_season_progress(entry_id: int) -> pd.DataFrame:
    """This manager's GAMEWEEK-BY-GAMEWEEK progress for the CURRENT (in
    progress) season -- distinct from load_manager_history's PAST, season-
    total-only rows, which the live API never updates mid-season for old
    seasons (see fpl_api.get_entry_history's docstring: the public API only
    exposes gw-by-gw detail for the season actually happening right now).
    Reads via _load_entry_history() (live API first, 60s ttl, file fallback)
    so this genuinely live-updates during/after a match rather than waiting
    on the next scheduled collector run. Returns an empty DataFrame before
    the collector/live API has any data for a gameweek (correct/expected
    before the season's first deadline has passed, not a bug after that)."""
    empty_cols = ["gw", "points", "total_points", "overall_rank", "bank", "value", "event_transfers", "event_transfers_cost", "points_on_bench", "overall_rank_percentage", "average_entry_score"]
    history = _load_entry_history(entry_id)
    if not history:
        return pd.DataFrame(columns=empty_cols)

    current = history.get("current", [])
    if not current:
        return pd.DataFrame(columns=empty_cols)

    # FPL's own real per-gameweek average score across ALL managers --
    # verified directly against bootstrap-static's events -- gives real
    # context for whether a gameweek's points were actually good, not just
    # a bare number with nothing to compare against. Best-effort: if no
    # bootstrap is available, average_entry_score is left null rather than
    # failing the whole function over a context nicety.
    average_by_gw = {}
    try:
        bootstrap = _load_bootstrap()
        average_by_gw = {e["id"]: e.get("average_entry_score") for e in bootstrap["events"]}
    except FileNotFoundError:
        pass

    df = pd.DataFrame([
        {
            "gw": g["event"],
            "points": g["points"],
            "total_points": g["total_points"],
            "overall_rank": g["overall_rank"],
            "bank": g["bank"] / 10.0,
            "value": g["value"] / 10.0,
            "event_transfers": g["event_transfers"],
            "event_transfers_cost": g["event_transfers_cost"],
            "points_on_bench": g["points_on_bench"],
            # FPL's own real "you're in the top X%" figure for this
            # gameweek's overall rank -- already computed by FPL itself, not
            # derived here. Cast from string (FPL publishes it as one).
            "overall_rank_percentage": float(g["overall_rank_percentage"]) if g.get("overall_rank_percentage") else None,
            "average_entry_score": average_by_gw.get(g["event"]),
        }
        for g in current
    ])
    return df.sort_values("gw").reset_index(drop=True)


def calculate_free_transfers(entry_id: int) -> int:
    """This manager's REAL banked free transfers going into the NEXT
    gameweek, computed from their actual transfer history -- not a manual
    guess/slider. FPL's real rule (verified against the live API's
    game_settings: max_extra_free_transfers == 4, i.e. 1 this week + 4
    banked == 5 max in a single week -- see optimizer.py's
    MAX_FREE_TRANSFERS_BANKED): each gameweek that passes with fewer
    transfers made than were available banks the difference forward (capped
    at 5 total); each transfer made consumes one banked transfer first, with
    any beyond that counted as a paid hit (already reflected in that
    gameweek's own event_transfers_cost, which this function doesn't need to
    re-derive).

    GW1 (the initial squad build) is EXCLUDED from this simulation --
    building your season-opening squad isn't a "transfer" in FPL's own
    accounting (event_transfers is 0 for GW1 regardless of squad size), so
    treating it as a transfer gameweek would incorrectly consume a bank
    entry. Free-transfer accounting genuinely starts from GW2 onward.

    Returns 1 (the standard single free transfer) if there's no season
    history to simulate from yet (e.g. only GW1 has been played) -- the
    correct real starting point for GW2, not a guess."""
    progress = load_current_season_progress(entry_id)
    if progress.empty:
        return 1

    banked = 1  # every manager starts GW2 with exactly 1 free transfer
    for _, row in progress[progress["gw"] > 1].sort_values("gw").iterrows():
        used = min(int(row["event_transfers"]), banked)
        banked = min(banked - used + 1, 1 + MAX_FREE_TRANSFERS_BANKED)
    return banked


@st.cache_data(ttl=60)
def chip_usage_status(entry_id: int) -> dict:
    """This manager's REAL chip usage so far THIS HALF of the season --
    which of Wildcard/Free Hit/Bench Boost/Triple Captain are still
    available right now, straight from FPL's own real data, not a hard
    "used once ever" assumption.

    FPL's real rule (verified directly against bootstrap-static's own
    `chips` array): EVERY chip -- not just Wildcard -- is available once
    per half of the season, each half with its own real start_event/
    stop_event gameweek range FPL itself publishes (e.g. 2026-27's first
    half: GW2-19, second half: GW20-38). A real bug in an earlier version
    of this function reported simple season-long "used: True" per chip
    name, which would have incorrectly shown a chip as permanently used
    after its first-half play even once the second half's fresh copy
    became available.

    Uses the real CURRENT gameweek (bootstrap's own is_current) to pick
    which half's window applies, then checks entry/{id}/history's `chips`
    array (each real entry: {"name": ..., "event": gw, "time": ...}) for
    a play whose gameweek falls within that specific half's real window --
    not just "was this chip name ever played this season."

    Returns {chip_name: {"used": bool, "gameweeks": [gw, ...], "half_start":
    int | None, "half_stop": int | None, "not_yet_open": bool}} for each of
    FPL's own real chip name codes (wildcard, freehit, bboost, 3xc).
    "gameweeks" lists every real play of that chip THIS HALF only (normally
    0 or 1, per FPL's own rule) -- "used" is empty/False for any chip not
    yet played in the CURRENT half, even if it was already played in an
    earlier half this season. "not_yet_open" is True (with half_start/
    half_stop both None) for a real, valid edge case verified directly:
    Wildcard/Free Hit's first-half window doesn't open until GW2, so at
    GW1 they're correctly "not yet available" -- neither used nor
    available right now, a genuinely distinct third state."""
    CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}
    raw = _load_bootstrap()
    current_events = [e["id"] for e in raw["events"] if e.get("is_current")]
    current_gw = current_events[0] if current_events else 1

    # Real per-chip half windows FPL itself publishes -- one row per
    # (chip name, half) pair, each with its own real start_event/stop_event.
    # Falls back to a single "whole season" window per chip if this field
    # is ever missing/malformed, so chip tracking degrades to the simpler
    # season-long behavior rather than crashing.
    chip_windows = raw.get("chips", [])
    half_by_chip = {}
    for window in chip_windows:
        name = window.get("name")
        start, stop = window.get("start_event"), window.get("stop_event")
        if name is None or start is None or stop is None:
            continue
        if start <= current_gw <= stop:
            half_by_chip[name] = (start, stop)

    history = _load_entry_history(entry_id)
    played = history.get("chips", []) if history else []

    status = {}
    for code, label in CHIP_NAMES.items():
        window = half_by_chip.get(code)
        if window is None:
            # A real, valid state -- not every chip's window has opened
            # yet at every gameweek (e.g. Wildcard/Free Hit's first-half
            # window doesn't start until GW2, so at GW1 they're correctly
            # "not yet available," not "used" or "available right now").
            # Reported distinctly rather than silently defaulting to a
            # full-season window, which would have hidden this real state.
            status[label] = {"used": False, "gameweeks": [], "half_start": None, "half_stop": None, "not_yet_open": True}
            continue
        half_start, half_stop = window
        gws_this_half = [
            chip.get("event") for chip in played
            if chip.get("name") == code and chip.get("event") is not None and half_start <= chip["event"] <= half_stop
        ]
        status[label] = {
            "used": len(gws_this_half) > 0,
            "gameweeks": gws_this_half,
            "half_start": half_start,
            "half_stop": half_stop,
            "not_yet_open": False,
        }
    return status


_DASHBOARD_CURRENT_SQUAD_FALLBACK = os.path.join(PROJECT_DIR, "data", "dashboard_current_squad.json")


@st.cache_data(ttl=60)
def load_current_squad_picks(entry_id: int, gw: int) -> dict:
    """This manager's REAL picks for one gameweek of the season actually in
    progress. Tries the real FPL API directly first (fpl_api.get_entry_picks,
    the same endpoint the collector itself uses) so a squad/points refresh
    is genuinely live (at most 60s old, st.cache_data's ttl) rather than
    waiting on the collector's own daily batch run -- this is what makes
    "live synced" real instead of a once-a-day snapshot. get_entry_picks()
    itself already returns None (not an exception) for a gameweek whose
    deadline hasn't passed yet, matching this function's existing contract.

    Falls back, in order, to: the collector's saved
    entry/{id}/picks/gw{n}.json (local dev environment with a recent
    snapshot), then data/dashboard_current_squad.json (a single,
    deliberately committed copy of this manager's own picks + that
    gameweek's live points, refreshed daily by the scheduled collector
    workflow -- see .github/workflows/weekly-collector.yml). Only reached
    if the live API call itself fails (network hiccup, FPL API down,
    offline dev environment) -- normal operation never needs these.
    Returns None if genuinely nothing's available in this environment."""
    try:
        live_picks = fpl_api.get_entry_picks(entry_id, gw)
        if live_picks is not None:
            _record_data_source("squad", "Live FPL API")
            return live_picks
    except Exception:
        pass
    path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "entry", str(entry_id), "picks", f"gw{gw}.json")
    if os.path.exists(path):
        _record_data_source("squad", "Local fallback")
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    if os.path.exists(_DASHBOARD_CURRENT_SQUAD_FALLBACK):
        _record_data_source("squad", "Committed fallback")
        with open(_DASHBOARD_CURRENT_SQUAD_FALLBACK, encoding="utf-8") as f:
            bundle = json.load(f)
        return bundle.get("picks") if bundle.get("gw") == gw else None
    return None


_POSITION_MAP_APP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


@st.cache_data(ttl=60)
def load_live_gw_points(gw: int) -> dict:
    """Every player's real points for one gameweek in progress (or finished).
    Tries the real FPL API directly first (fpl_api.get_event_live(), the
    same endpoint the collector uses, one call for every player rather than
    N per-player requests) -- refreshed at most 60s old (st.cache_data's
    ttl) so gameweek points genuinely update live during a match, matching
    how FPL's own app itself only refreshes provisional bonus/live points
    roughly once a minute.

    Falls back, in order, to the collector's saved
    data/raw/2026-27/live/gw{n}.json, then the same
    data/dashboard_current_squad.json bundle load_current_squad_picks uses.
    Only reached if the live API call fails. Returns an empty dict if
    genuinely nothing's available for this gameweek in any form."""
    try:
        live = fpl_api.get_event_live(gw)
        return {e["id"]: e["stats"]["total_points"] for e in live["elements"]}
    except Exception:
        pass
    path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "live", f"gw{gw}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            live = json.load(f)
        return {e["id"]: e["stats"]["total_points"] for e in live["elements"]}
    if os.path.exists(_DASHBOARD_CURRENT_SQUAD_FALLBACK):
        with open(_DASHBOARD_CURRENT_SQUAD_FALLBACK, encoding="utf-8") as f:
            bundle = json.load(f)
        if bundle.get("gw") == gw:
            return {int(k): v for k, v in bundle.get("live_points", {}).items()}
    return {}


@st.cache_data(ttl=60)
def load_live_gw_stats(gw: int) -> dict:
    """Every player's FULL real per-gameweek stats dict for one gameweek
    (minutes, goals_scored, assists, total_points, bonus, bps, etc. --
    every field FPL's own event/{gw}/live endpoint returns per player, not
    a fixed subset), keyed by player id. Same live-first/60s-ttl/fallback
    pattern as load_live_gw_points/load_live_gw_minutes -- kept as a
    separate function (rather than changing what those two return) so
    existing callers of the narrower point/minutes-only functions are
    unaffected; this one is for callers that need the fuller picture (see
    build_live_squad_df's hover-tooltip fields on My Squad).

    `bonus` here is FPL's own REAL bonus points already awarded for this
    gameweek -- 0 until bonus is calculated (mid-match or shortly after
    full time), then the real final number once it is. Deliberately not a
    projected/expected bonus derived from BPS ranking -- BPS ranking
    changes constantly while a match is live, so a "projected bonus" would
    be this project's own guess dressed up as a fact FPL doesn't publish,
    not a real number.

    Falls back to the collector's saved data/raw/2026-27/live/gw{n}.json if
    the live call fails. Returns an empty dict if genuinely nothing's
    available."""
    try:
        live = fpl_api.get_event_live(gw)
        return {e["id"]: e["stats"] for e in live["elements"]}
    except Exception:
        pass
    path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "live", f"gw{gw}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        live = json.load(f)
    return {e["id"]: e["stats"] for e in live["elements"]}


@st.cache_data(ttl=60)
def load_live_gw_minutes(gw: int) -> dict:
    """Every player's real MINUTES for one gameweek -- used to tell apart
    "played and scored 0" from "didn't get any game time at all," a
    distinction a bare points number can't make (0 pts reads as a harsh/
    unfair result for a player who simply wasn't selected to play, when it's
    really just "nothing to report yet"). Tries the real FPL API first
    (fpl_api.get_event_live(), same live endpoint as load_live_gw_points,
    60s ttl) for genuinely live minutes, not once-a-day-stale data.

    Falls back to the collector's saved data/raw/2026-27/live/gw{n}.json if
    the live call fails. No further fallback bundle for this one -- the
    committed dashboard_current_squad.json fallback only stores points, not
    minutes (see refresh_dashboard_fallbacks.py) -- returns an empty dict
    in that case, and callers should treat a missing entry as unknown, not
    as "definitely played 0 minutes.\""""
    try:
        live = fpl_api.get_event_live(gw)
        return {e["id"]: e["stats"]["minutes"] for e in live["elements"]}
    except Exception:
        pass
    path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "live", f"gw{gw}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        live = json.load(f)
    return {e["id"]: e["stats"]["minutes"] for e in live["elements"]}


@st.cache_data(ttl=60)
def _team_fixture_started(gw: int) -> dict:
    """Real, per-team "has this team's gameweek-{gw} match actually kicked
    off" flag, from fixtures.csv's own real `started` field -- checked
    directly against the live API alongside `finished`: `started` flips
    True the moment a match kicks off and stays True for the rest of the
    gameweek, while `finished`/`finished_provisional` only flip once the
    match (or its bonus points) are done. Used to tell apart a squad
    member's real 0 minutes because their match simply hasn't happened yet
    this gameweek vs. their match already being over and they didn't
    feature -- two different real situations a bare "0 pts"/generic
    "no game time" label would otherwise conflate.

    Returns {team_name: True/False}. A team missing from the result
    (shouldn't normally happen for a real fixture list) should be treated
    by callers as "unknown," not "hasn't started.\""""
    fx = _load_fixtures_df()
    if fx.empty:
        return {}
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    gw_fixtures = fx[fx["event"] == gw]
    started = {}
    for _, row in gw_fixtures.iterrows():
        home, away = team_by_id.get(row["team_h"]), team_by_id.get(row["team_a"])
        if home:
            started[home] = bool(row["started"])
        if away:
            started[away] = bool(row["started"])
    return started


def build_live_squad_df(picks_data: dict, gw: int) -> pd.DataFrame:
    """Turn one gameweek's real picks (from load_current_squad_picks) into a
    DataFrame in the same shape render_pitch()/optimize_squad() already
    expect (player_id/name/position/team/cost/predicted_points/
    in_starting_xi), so this manager's REAL squad can reuse the exact same
    pitch-view rendering as every optimizer-built squad -- no separate
    display logic to maintain. `predicted_points` here is each player's REAL
    points scored that gameweek (from load_live_gw_points), not a
    prediction -- named that only for compatibility with the shared
    rendering code, which doesn't care what produced the number."""
    # load_current_squad_picks() can genuinely return None (documented on
    # that function itself -- e.g. this gameweek's picks aren't available
    # in any form yet). Currently unreachable from app.py's one real caller
    # (which already only calls this after confirming picks_data isn't
    # None), but guarded here too rather than relying on every future
    # caller to remember that precondition -- a raw KeyError/TypeError from
    # indexing into None is a worse failure mode than an empty DataFrame.
    if not picks_data:
        return pd.DataFrame()
    raw = _load_bootstrap()
    element_by_id = {p["id"]: p for p in raw["elements"]}
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    live_points = load_live_gw_points(gw)
    live_minutes = load_live_gw_minutes(gw)
    live_stats = load_live_gw_stats(gw)
    fixtures_by_team = team_upcoming_fixtures(3)
    fixture_started_by_team = _team_fixture_started(gw)

    rows = []
    for pick in picks_data["picks"]:
        eid = pick["element"]
        player = element_by_id.get(eid)
        if player is None:
            continue
        # Distinguishes "played and scored 0" from "didn't get any minutes
        # at all" -- a bare 0 reads as an unfairly harsh result for a bench
        # player who simply wasn't selected to play, when it's really just
        # "nothing to report yet." Missing from live_minutes entirely (empty
        # dict, e.g. no fallback data) is treated as unknown, not as 0
        # minutes -- see load_live_gw_minutes' docstring.
        minutes = live_minutes.get(eid)
        team_name = team_by_id.get(player["team"])
        # A real 0-minutes player is further split by whether their team's
        # own real fixture has actually kicked off yet this gameweek (see
        # _team_fixture_started) -- "hasn't played yet" (fixture not
        # started) and "played 0 minutes in a finished/live match" are two
        # different real situations, not the same "no game time" state.
        fixture_started = fixture_started_by_team.get(team_name)
        # Real per-gameweek stats for the My Squad hover tooltip -- minutes,
        # goals, assists, real bonus already awarded, and the real
        # unmultiplied gameweek total (distinct from predicted_points below,
        # which IS multiplier-applied for captaincy -- the tooltip shows the
        # player's own real total before any captain doubling, since that's
        # the number FPL itself reports for the player individually).
        stats = live_stats.get(eid, {})
        rows.append({
            "player_id": eid,
            "player_code": player["code"],
            "name": f"{player['first_name']} {player['second_name']}",
            "position": _POSITION_MAP_APP[player["element_type"]],
            "team": team_name,
            "cost": player["now_cost"] / 10.0,
            "sell_price": pick.get("selling_price", player["now_cost"]) / 10.0,
            "predicted_points": live_points.get(eid, 0) * pick["multiplier"],
            "did_not_play": minutes == 0,
            "fixture_started": fixture_started,
            "minutes_played": stats.get("minutes"),
            "goals_scored": stats.get("goals_scored"),
            "assists": stats.get("assists"),
            "bonus": stats.get("bonus"),
            "gw_total_points": stats.get("total_points"),
            # FPL's own real, official Team of the Week flag for THIS
            # gameweek -- already fetched via live_stats above (the same
            # event/{gw}/live call load_live_gw_points/load_live_gw_stats
            # use), just never attached to the live-squad row before now.
            # _player_card_html() already renders a badge for this column
            # when present (built originally for historical/optimizer
            # pools) -- this was a real gap: the badge worked everywhere
            # EXCEPT the one place (My Squad) a manager would most want to
            # know FPL's own Dream Team agreed with their real picks.
            "in_dreamteam": stats.get("in_dreamteam"),
            "in_starting_xi": pick["multiplier"] > 0,
            "is_captain": pick["is_captain"],
            "is_vice_captain": pick["is_vice_captain"],
            # Links this squad view into the SAME real fixture-difficulty
            # data Transfers uses (see team_upcoming_fixtures) -- shown as a
            # color-coded strip on each card by _player_card_html, rather
            # than being a separate, disconnected fixture display.
            "next_fixtures": fixtures_by_team.get(team_name, []),
            # FPL's OWN real "expected points next gameweek" prediction --
            # not derived here, taken directly from bootstrap-static, since
            # it already factors in FPL's own view of form + fixture +
            # availability. Used by suggest_captain() below to recommend a
            # captain from THIS squad using the same real number FPL itself
            # publishes, rather than a separate homegrown estimate.
            "ep_next": float(player.get("ep_next") or 0),
            # Real, confirmed set-piece duty -- FPL's own penalties_order
            # field (== 1 means this player is their club's PRIMARY penalty
            # taker, not a guess). Shown as a badge on the pitch card by
            # _player_card_html, same pattern as the captain/dreamteam
            # badges already there.
            "is_penalty_taker": player.get("penalties_order") == 1,
        })
    return pd.DataFrame(rows)


def suggest_captain(squad_df: pd.DataFrame) -> pd.Series:
    """Recommend a captain from a real live squad (build_live_squad_df's
    output) using FPL's OWN ep_next field -- the same real, published
    "expected points next gameweek" number bootstrap-static exposes for
    every player, not a separate homegrown prediction. Only considers
    STARTING XI players (captaining a bench player who might not even play
    is never the right call, regardless of their ep_next). Returns the
    starter with the highest ep_next as a pandas Series (one row of
    squad_df); returns None if the squad has no starters with a positive
    ep_next (e.g. very early in a season before FPL's own model has enough
    signal, or a completely empty squad)."""
    starters = squad_df[squad_df["in_starting_xi"]]
    candidates = starters[starters["ep_next"] > 0]
    if candidates.empty:
        return None
    # A tie on ep_next (real and not rare -- checked directly: 3 starters at
    # exactly 4.0 in a real GW1 squad) breaks toward attacking output, since
    # captaincy doubles the SAME real points either way, but an attacker's
    # ep_next carries more upside variance (a goal/assist swing) than a
    # goalkeeper's or defender's floor-heavy one -- position order here
    # (FWD > MID > DEF > GK) is the standard "attacking upside" ordering,
    # not an arbitrary tiebreak.
    POSITION_PRIORITY = {"FWD": 0, "MID": 1, "DEF": 2, "GK": 3}
    candidates = candidates.copy()
    candidates["_tiebreak"] = candidates["position"].map(POSITION_PRIORITY)
    best = candidates.sort_values(["ep_next", "_tiebreak"], ascending=[False, True]).iloc[0]
    return best.drop("_tiebreak")


_DASHBOARD_LEAGUES_FALLBACK = os.path.join(PROJECT_DIR, "data", "dashboard_leagues.json")


@st.cache_data(ttl=60)
def load_joined_leagues(entry_id: int) -> list:
    """This manager's PRIVATE classic leagues (joined by code, not FPL's
    auto-generated global/region/club leagues -- league_type == "x", same
    filter snapshot.py's collector itself uses), each with its full real
    standings. Tries the real FPL API directly first (fpl_api.get_entry()
    for the league id list, then fpl_api.get_league_standings() per league,
    same calls the collector makes) so standings are genuinely live (60s
    ttl) rather than a once-a-day batch snapshot.

    Falls back, in order, to the collector's saved
    entry/{id}/leagues/{league_id}.json files, then
    data/dashboard_leagues.json (a single, deliberately committed bundle of
    every private league's standings, refreshed daily by the scheduled
    collector workflow). Only reached if the live API calls fail. Returns
    an empty list if genuinely nothing's available in this environment."""
    try:
        entry_info = fpl_api.get_entry(entry_id)
        classic_leagues = entry_info.get("leagues", {}).get("classic", [])
        private_leagues = [lg for lg in classic_leagues if lg.get("league_type") == "x"]
        standings = [fpl_api.get_league_standings(lg["id"]) for lg in private_leagues]
        _record_data_source("standings", "Live FPL API")
        return standings
    except Exception:
        pass
    leagues_dir = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "entry", str(entry_id), "leagues")
    if os.path.isdir(leagues_dir):
        leagues = []
        for fname in sorted(os.listdir(leagues_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(leagues_dir, fname), encoding="utf-8") as f:
                leagues.append(json.load(f))
        if leagues:
            _record_data_source("standings", "Local fallback")
            return leagues
    if os.path.exists(_DASHBOARD_LEAGUES_FALLBACK):
        _record_data_source("standings", "Committed fallback")
        with open(_DASHBOARD_LEAGUES_FALLBACK, encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data(ttl=60)
def scout_picks_pool(_features_df: pd.DataFrame, prior_season: str = "2025-26") -> pd.DataFrame:
    """This project's own 'Scout Picks' -- a pre-season recommended squad in
    the spirit of FPL's official editorial Scout Picks article, but built from
    real, checkable signals instead of human commentary (which isn't
    structured API data and has no stable weekly URL to fetch -- checked
    directly: article ids are unpredictable and the listing page needs JS
    rendering this project's lightweight collector can't do). Starts from
    preseason_pool()'s predicted_points (live price + prior-season closing
    form) and adds two real, verified boosts on top:

    1. EASY GW1 FIXTURE: a real boost for players whose actual GW1 opponent
       (from the collector's own fixtures.csv, resolved via the matching
       bootstrap snapshot's team-id mapping) is a team newly promoted to the
       Premier League this season -- verified directly by diffing this
       season's team list against last season's (features.parquet), not
       assumed from names: confirmed {Hull City, Ipswich Town, Coventry City}
       are the actual 2026-27 new arrivals, matching what FPL's own Scout
       Picks article names for exactly this reason.
    2. SET-PIECE DUTY: a real boost for players FPL's own bootstrap-static
       flags as a club's primary penalty taker (penalties_order == 1) --
       genuine set-piece priority data, not a guess.

    Returns the same shape as preseason_pool() plus a `scout_reasons` column
    (a short string explaining why a player got a boost, or empty if none
    applied) so the dashboard can show its own reasoning per player, same
    spirit as the real article's player-by-player commentary."""
    pool = preseason_pool(_features_df, prior_season)

    raw = _load_bootstrap()
    team_id_to_name = {t["id"]: t["name"] for t in raw["teams"]}
    penalty_takers = {p["id"] for p in raw["elements"] if p.get("penalties_order") == 1}

    prior_teams = set(_features_df[_features_df["season"] == prior_season]["team"].unique())
    current_teams = set(team_id_to_name.values())
    promoted_teams = current_teams - prior_teams

    fixtures_path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "fixtures.csv")
    gw1_opponent_by_team = {}
    if os.path.exists(fixtures_path):
        fx = pd.read_csv(fixtures_path)
        gw1 = fx[fx["event"] == 1]
        for _, row in gw1.iterrows():
            home, away = team_id_to_name.get(row["team_h"]), team_id_to_name.get(row["team_a"])
            if home and away:
                gw1_opponent_by_team[home] = away
                gw1_opponent_by_team[away] = home

    EASY_FIXTURE_BOOST = 1.5
    PENALTY_TAKER_BOOST = 1.0

    pool = pool.copy()
    pool["scout_reasons"] = ""
    boosted = pool["predicted_points"].copy()

    for idx, row in pool.iterrows():
        reasons = []
        opponent = gw1_opponent_by_team.get(row["team"])
        if opponent and opponent in promoted_teams:
            boosted[idx] += EASY_FIXTURE_BOOST
            reasons.append(f"GW1 vs promoted {opponent}")
        if row["player_id"] in penalty_takers:
            boosted[idx] += PENALTY_TAKER_BOOST
            reasons.append("club's #1 penalty taker")
        pool.at[idx, "scout_reasons"] = ", ".join(reasons)

    pool["predicted_points"] = boosted
    return pool


def _latest_bootstrap_path() -> str:
    """Same fallback logic as optimizer.py's load_latest_prices(): data/raw/ is
    gitignored, so a fresh deploy has no timestamped snapshot -- falls back to
    the deliberately-committed data/dashboard_bootstrap.json."""
    pattern = os.path.join(PROJECT_DIR, "data", "raw", "*", "bootstrap", "bootstrap_*.json")
    paths = sorted(glob.glob(pattern))
    if paths:
        return paths[-1]
    fallback = os.path.join(PROJECT_DIR, "data", "dashboard_bootstrap.json")
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(
        f"No bootstrap snapshot found, and no fallback at {fallback} -- "
        f"run the collector (src/collector/snapshot.py) at least once first."
    )


@st.cache_data(ttl=60)
def _load_bootstrap() -> dict:
    """Live-first replacement for every `with open(_latest_bootstrap_path())`
    call site: calls the real FPL bootstrap-static API directly (the same
    endpoint fpl_api.get_bootstrap_static() the collector itself uses) so
    scores/points/prices/ownership are genuinely live -- refreshed at most
    60 seconds old (st.cache_data's ttl), not once-a-day-batch stale. Falls
    back to _latest_bootstrap_path()'s file (local data/raw/ snapshot, then
    the committed data/dashboard_bootstrap.json) if the live call fails for
    any reason (network hiccup, FPL API down, offline dev environment) --
    every caller keeps working exactly as before, just live when possible.

    A short TTL (not 0/none) rather than no caching at all: FPL's own site
    itself only updates provisional bonus/live points roughly once a minute
    during matches, so re-fetching more often than that buys nothing real
    and just adds load for no benefit."""
    try:
        data = fpl_api.get_bootstrap_static()
        _record_data_source("bootstrap", "Live FPL API")
        return data
    except Exception:
        _record_data_source("bootstrap", "Committed fallback")
        with open(_latest_bootstrap_path(), encoding="utf-8") as f:
            return json.load(f)


@st.cache_data(ttl=60)
def _current_season_label() -> str:
    """The real, current season label (e.g. "2026-27"), derived from the
    live bootstrap's own first gameweek deadline -- same derivation
    src/collector/snapshot.py's own _season_label() uses, kept as a
    separate small function here rather than importing that script module
    (which carries its own CLI/argparse-oriented top-level code this app
    has no reason to depend on).

    Fixes a real bug found in an audit: every data/raw/ fallback path in
    this file used to hardcode the literal string "2026-27" -- correct
    today, but silently wrong (pointing at a folder that will no longer
    exist) the day the season rolls over to 2027-28. Every caller below
    now derives this fresh from live data instead of a hardcoded literal."""
    raw = _load_bootstrap()
    first_deadline = raw["events"][0]["deadline_time"]
    year = int(first_deadline[:4])
    return f"{year}-{str(year + 1)[2:]}"


def is_gameweek_live() -> bool:
    """Real, current "is a gameweek actually in progress right now" check --
    FPL's own is_current flag AND NOT finished (checked directly: is_current
    stays True for the current gameweek even after full time, until the
    NEXT gameweek's deadline passes, so is_current alone isn't enough --
    finished only flips once bonus points are fully locked in, correctly
    staying False while a match is still live or awaiting bonus).

    Used to gate auto-refresh (see app.py's My Squad tab): polling FPL's
    live API every 60s is only worth doing while a real gameweek is
    actually live -- pointless (and wasteful) the rest of the week, when
    nothing on this page is actually changing minute to minute."""
    try:
        raw = _load_bootstrap()
    except FileNotFoundError:
        return False
    for event in raw.get("events", []):
        if event.get("is_current"):
            return not event.get("finished", False)
    return False


@st.cache_data(ttl=60)
def sidebar_summary(entry_id: int) -> dict:
    """Real, live glanceable data for the sidebar -- total points, overall
    rank, real "top X%" figure, and the next real gameweek's deadline
    (FPL's own bootstrap-static events, whichever has is_next set). Used
    to replace the sidebar's earlier static content (a title and a
    hardcoded description of this project's own data pipeline -- dev-
    facing documentation, not something useful to someone actually using
    the app to manage their team) with something that's actually live and
    relevant no matter which tab is open.

    Returns {"total_points": int | None, "overall_rank": int | None,
    "top_pct": float | None, "next_gw": int | None, "next_deadline": str |
    None (ISO 8601, FPL's own real format), "squad_next_fixtures": list}.
    "squad_next_fixtures" is a real, compact list of this manager's
    CURRENT squad's real next-gameweek opponents (one entry per squad
    player's real team, deduplicated -- several squad members can share a
    team, e.g. two Arsenal players, and should only produce one fixture
    row, not a repeated one) with FPL's own real 1-5 difficulty rating
    (same field/color scheme every other fixture display in this app
    already uses) -- {"team": str, "opponent": str, "is_home": bool,
    "difficulty": int}. Fetched directly from the manager's own real,
    most-recently-collected picks rather than reading
    st.session_state["built_squad"] -- the sidebar renders before My
    Squad's own fragment builds that session-state value on a fresh page
    load, so relying on it here would show nothing on first paint. Empty
    list (not an error) if no squad has been collected yet.

    Any field is None if that specific real data isn't available yet
    (e.g. no gameweek collected yet for total_points/overall_rank, or
    genuinely no next gameweek left in the season for next_gw/
    next_deadline) -- never a guess or a zero standing in for missing
    data."""
    progress = load_current_season_progress(entry_id)
    total_points = overall_rank = top_pct = None
    if not progress.empty:
        latest = progress.iloc[-1]
        total_points = int(latest["total_points"])
        overall_rank = int(latest["overall_rank"])
        if pd.notna(latest.get("overall_rank_percentage")):
            top_pct = float(latest["overall_rank_percentage"])

    next_gw = next_deadline = current_gw = None
    try:
        raw = _load_bootstrap()
        for event in raw.get("events", []):
            if event.get("is_next"):
                next_gw = event["id"]
                next_deadline = event["deadline_time"]
            if event.get("is_current"):
                current_gw = event["id"]
    except FileNotFoundError:
        pass

    squad_next_fixtures = []
    if current_gw is not None:
        try:
            picks_data = load_current_squad_picks(entry_id, current_gw)
            if picks_data:
                squad_df = build_live_squad_df(picks_data, current_gw)
                if not squad_df.empty:
                    fixtures_by_team = team_upcoming_fixtures(1)
                    seen_teams = set()
                    for team in squad_df["team"]:
                        if team in seen_teams:
                            continue
                        seen_teams.add(team)
                        team_fixtures = fixtures_by_team.get(team, [])
                        if team_fixtures:
                            f = team_fixtures[0]
                            squad_next_fixtures.append({
                                "team": team, "opponent": f["opponent"],
                                "opponent_short": f.get("opponent_short", f["opponent"]),
                                "is_home": f["is_home"], "difficulty": f["difficulty"],
                                "gw": f["gw"], "kickoff_time": f.get("kickoff_time"),
                            })
        except Exception:
            pass  # sidebar fixtures are a nice-to-have -- never break the rest of the summary over this

    return {
        "total_points": total_points,
        "overall_rank": overall_rank,
        "top_pct": top_pct,
        "next_gw": next_gw,
        "next_deadline": next_deadline,
        "squad_next_fixtures": squad_next_fixtures,
    }


def _fixtures_path() -> str:
    """Same fallback pattern as _latest_bootstrap_path(): data/raw/2026-27/
    fixtures.csv is gitignored (lives under data/raw/), so a fresh Streamlit
    Cloud deploy has none of it and every fixture-dependent feature (PL
    Table, fixture-difficulty strips/adjustments) would silently show
    nothing. Falls back to the deliberately-committed, non-timestamped
    data/dashboard_fixtures.csv (refreshed by
    src/collector/refresh_dashboard_fallbacks.py, same day-stale bound
    already accepted for data/dashboard_bootstrap.json). Returns None (not
    an exception) if neither exists -- these features already treat a
    missing fixtures file as "nothing collected yet," not an error."""
    live_path = os.path.join(PROJECT_DIR, "data", "raw", _current_season_label(), "fixtures.csv")
    if os.path.exists(live_path):
        return live_path
    fallback = os.path.join(PROJECT_DIR, "data", "dashboard_fixtures.csv")
    if os.path.exists(fallback):
        return fallback
    return None


@st.cache_data(ttl=60)
def _load_fixtures_df() -> pd.DataFrame:
    """Live-first replacement for reading _fixtures_path() as a CSV: calls
    the real FPL fixtures API directly (fpl_api.get_fixtures(), same schema
    as fixtures.csv -- checked directly, identical column names) so real
    match scores/results are live (60s ttl) rather than waiting on the
    once-a-day collector batch -- this is what makes PL Table and every
    fixture-difficulty feature genuinely live instead of a day stale.

    Falls back to _fixtures_path()'s file (local data/raw/ snapshot, then
    the committed data/dashboard_fixtures.csv) if the live call fails.
    Returns an empty DataFrame (not an exception) if neither the live call
    nor any fallback file is available -- callers already treat that as
    "nothing collected yet.\""""
    try:
        fixtures = pd.DataFrame(fpl_api.get_fixtures())
        _record_data_source("fixtures", "Live FPL API")
        return fixtures
    except Exception:
        _record_data_source("fixtures", "Local/committed fallback")
        pass
    path = _fixtures_path()
    if path is None:
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=60)
def live_price_changes() -> pd.DataFrame:
    """Real 2026-27 price movement SO FAR this season, straight from FPL's
    own bootstrap-static -- `now_cost` (current price) and `cost_change_start`
    (FPL's own real cumulative change since the season's opening prices,
    verified directly against bootstrap-static: positive = risen, negative =
    fallen). No GW-by-GW historical table needed here, unlike the Historical
    page's season_insights() -- FPL tracks this delta itself in real time, so
    this is always exactly as current as the latest collected bootstrap
    snapshot (refreshed daily by the scheduled collector workflow -- see
    Automated Collection in the README -- so it updates week by week
    automatically as the season progresses, no separate wiring needed).

    Returns every player with any real price movement so far, sorted by
    biggest riser first, with columns: name, position, team, start_cost
    (now_cost - cost_change_start, i.e. back-derived from FPL's own delta,
    not a separate lookup), cost (current), price_change. Empty (not an
    error) if literally nobody has moved yet, which is the correct state
    very early in a season before FPL's price-change algorithm has reacted
    to any real transfer activity."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    rows = []
    for p in raw["elements"]:
        change = p["cost_change_start"]
        if change == 0:
            continue
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "price_change": change / 10.0,
            "start_cost": (p["now_cost"] - change) / 10.0,
            "net_transfers": p["transfers_in_event"] - p["transfers_out_event"],
        })
    df = pd.DataFrame(rows, columns=["name", "position", "team", "start_cost", "cost", "price_change", "net_transfers"])
    return df.sort_values("price_change", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=60)
def likely_price_movers(top_n: int = 10) -> pd.DataFrame:
    """Players with real, current transfer MOMENTUM (net transfers this
    gameweek: transfers_in_event - transfers_out_event, both real FPL fields
    verified directly against bootstrap-static) who HAVEN'T had their price
    move yet -- a real, public leading indicator of who's likely to rise or
    fall soon, distinct from live_price_changes() (which shows movement that
    has ALREADY happened). Excludes anyone already in live_price_changes()'s
    output, since a player already moving doesn't need a "likely to move"
    flag -- links the two features together rather than letting them overlap
    silently.

    Returns up to top_n risers (positive net transfers) and top_n fallers
    (negative net transfers) combined, sorted by |net_transfers| descending,
    with columns: name, position, team, cost, net_transfers. Real momentum
    numbers reset each gameweek (transfers_in_event is THIS gameweek's
    activity, not cumulative), so this naturally refreshes automatically as
    the collector runs -- same "no separate wiring needed" property as
    live_price_changes()."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    already_moved = set(live_price_changes()["name"])

    rows = []
    for p in raw["elements"]:
        net = p["transfers_in_event"] - p["transfers_out_event"]
        if net == 0:
            continue
        name = f"{p['first_name']} {p['second_name']}"
        if name in already_moved:
            continue
        rows.append({
            "name": name,
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "net_transfers": net,
        })
    df = pd.DataFrame(rows, columns=["name", "position", "team", "cost", "net_transfers"])
    df["_abs"] = df["net_transfers"].abs()
    return df.sort_values("_abs", ascending=False).drop(columns=["_abs"]).head(top_n * 2).reset_index(drop=True)


@st.cache_data(ttl=60)
def tonight_price_projections(top_n: int = 10) -> pd.DataFrame:
    """FPL's OWN real price-change forecast for the very next update --
    distinct from likely_price_movers() (this project's own momentum-based
    guess from transfers_in_event/transfers_out_event). This is FPL's own
    published projection, read verbatim from each player's real
    `price_change_projections` list (offset 0 = the next scheduled price
    update) and `likelihood` field (a real -5..+5 scale FPL itself computes
    -- verified directly against bootstrap-static: -5 is their strongest
    "will fall" signal, +5 their strongest "will rise" signal, 0 means no
    change expected).

    Deliberately doesn't claim a specific clock time for "tonight's"
    update -- FPL's public API doesn't expose one, and this project only
    surfaces fields it can verify directly rather than assuming a schedule.

    Returns up to top_n likely risers (likelihood > 0) and top_n likely
    fallers (likelihood < 0), sorted by |likelihood| descending, with
    columns: name, position, team, cost, projected_percent, likelihood.
    Players already excluded from FPL's own price-change calculation
    (`price_change_calibrating` -- new signings/promoted-team players FPL
    hasn't built enough transfer history on yet) are skipped, since their
    projection field isn't meaningful yet."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    rows = []
    for p in raw["elements"]:
        if p.get("price_change_calibrating"):
            continue
        projections = p.get("price_change_projections") or []
        tonight = next((proj for proj in projections if proj.get("offset") == 0), None)
        if tonight is None or tonight.get("likelihood") == 0:
            continue
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "projected_percent": float(tonight["projected_percent"]),
            "likelihood": tonight["likelihood"],
        })
    df = pd.DataFrame(rows, columns=["name", "position", "team", "cost", "projected_percent", "likelihood"])
    if df.empty:
        return df
    df["_abs"] = df["likelihood"].abs()
    return df.sort_values("_abs", ascending=False).drop(columns=["_abs"]).head(top_n * 2).reset_index(drop=True)


@st.cache_data(ttl=60)
def differential_finder(max_ownership: float = 10.0, min_ep_next: float = 2.0, top_n: int = 15) -> pd.DataFrame:
    """Real 'differential' picks -- low-owned players (FPL's own real
    selected_by_percent field) with real, meaningful upside (FPL's own
    ep_next, the same field suggest_captain()/the Chip Advisor tab already
    use), rather than a homegrown score. A genuine FPL strategy concept
    (bringing in a player few other managers have, for a rank-gaining edge
    if they do well) quantified from real, checkable numbers, not a vague
    "under the radar" guess.

    max_ownership: exclude anyone owned by more than this % of managers --
    default 10% is a common real-world differential threshold, not an
    arbitrary project-specific number.
    min_ep_next: exclude anyone FPL itself doesn't expect to score
    meaningfully next gameweek -- a differential nobody expects to actually
    perform isn't a useful pick regardless of how low-owned they are.

    Returns up to top_n players sorted by ep_next descending, with columns:
    name, position, team, cost, selected_by_percent, ep_next,
    is_penalty_taker (FPL's own penalties_order == 1 -- confirmed set-piece
    duty is a real reason a low-owned player's upside is more trustworthy
    than ep_next alone would suggest, same signal build_live_squad_df's
    penalty-taker badge already surfaces on squad cards)."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    rows = []
    for p in raw["elements"]:
        owned = float(p["selected_by_percent"] or 0)
        ep_next = float(p["ep_next"] or 0)
        if owned > max_ownership or ep_next < min_ep_next:
            continue
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "selected_by_percent": owned,
            "ep_next": ep_next,
            "is_penalty_taker": p.get("penalties_order") == 1,
        })
    df = pd.DataFrame(rows, columns=["name", "position", "team", "cost", "selected_by_percent", "ep_next", "is_penalty_taker"])
    return df.sort_values("ep_next", ascending=False).head(top_n).reset_index(drop=True)


@st.cache_data(ttl=60)
def ep_next_player_pool() -> pd.DataFrame:
    """Every real, currently-available player, in the exact shape
    optimize_squad()/optimize_transfers() expect (player_id/position/team/
    cost/predicted_points), with predicted_points set to FPL's own real
    `ep_next` field -- the same real "expected points next gameweek" number
    suggest_captain()/differential_finder()/the Chip Advisor tab's Bench
    Boost and Triple Captain sections already use.

    Built specifically to let Chip Advisor's Free Hit/Wildcard check reuse
    the SAME real single-gameweek signal already used elsewhere on this
    tab, rather than preseason_pool()'s last-season-closing-form
    predicted_points -- mixing the two would silently compare a squad's
    real next-gameweek ep_next total against an "optimal" squad scored on
    a completely different (stale, prior-season) metric, an apples-to-
    oranges comparison that would look like a real projection while not
    being one.

    A genuinely unavailable player (status != 'a') is excluded entirely --
    optimizing a hypothetical Free Hit/Wildcard squad around an injured
    player's real ep_next would recommend a squad that can't actually
    play, defeating the point of a rebuild-timing check."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    rows = []
    for p in raw["elements"]:
        if p["status"] != "a":
            continue
        rows.append({
            "player_id": p["id"],
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "predicted_points": float(p["ep_next"] or 0),
        })
    return pd.DataFrame(rows, columns=["player_id", "name", "position", "team", "cost", "predicted_points"])


@st.cache_data(ttl=60)
def league_wide_status_flags() -> pd.DataFrame:
    """Every real, currently-flagged player league-wide (not just this
    manager's own squad) -- the SAME real FPL fields (status/news/
    chance_of_playing_next_round) the Transfers tab already uses to flag a
    squad member as injured/suspended/doubtful, just applied to every
    player instead of only the 15 in one manager's squad. Meant for
    scouting a potential transfer-IN too: a low-owned name with a scary
    points total might just be a player who's been out injured, not a bad
    pick -- and a fringe replacement can be checked for their OWN status
    before being suggested.

    Returns name, position, team, cost, selected_by_percent, status, news,
    chance_of_playing_next_round for every player whose real status != 'a'
    (available), sorted by ownership descending (higher-owned flags are the
    ones most managers actually need to know about first)."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    rows = []
    for p in raw["elements"]:
        if p["status"] == "a":
            continue
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "cost": p["now_cost"] / 10.0,
            "selected_by_percent": float(p["selected_by_percent"] or 0),
            "status": p["status"],
            "news": p.get("news") or "",
            "chance_of_playing_next_round": p.get("chance_of_playing_next_round"),
        })
    df = pd.DataFrame(rows, columns=[
        "name", "position", "team", "cost", "selected_by_percent",
        "status", "news", "chance_of_playing_next_round",
    ])
    return df.sort_values("selected_by_percent", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=60)
def rotation_risk_flags(squad_ids: tuple) -> pd.DataFrame:
    """Real "out of favor, not injured" transfer-out signal -- distinct
    from the existing injury/suspension check (FPL's own real `status`
    field), which only catches a player who's genuinely unavailable.
    Requested directly: a squad member can be perfectly fit (status=='a',
    no news) while their real manager simply isn't picking them -- real 0
    minutes despite an available fixture, a materially different problem
    Transfers previously had no way to flag.

    Bar (per explicit request): real 0 minutes in EACH of the last 2
    real, actually-played gameweeks (not just the most recent one -- a
    single rested/late-sub week is real but weak evidence on its own;
    two zero-minute gameweeks in a row is a genuine pattern), AND real
    `form` below 2.0 (FPL's own rolling-average field, the same real
    signal Transfers/differential/captain logic elsewhere in this app
    already treats as the closest thing to genuine current-season
    signal) -- combining both so a player who's rotated but still
    performing when used isn't incorrectly flagged.

    Uses fpl_api.get_player_summary() (real per-gameweek history) per
    squad player -- bounded to at most 15 real API calls (one manager's
    squad), not the full league-wide 587-player case
    get_all_player_summaries()' deliberate rate-limiting delay exists
    for, so no artificial delay is added here.

    Returns name, position, team, minutes_last_2 (list of the real last 2
    gameweeks' minutes), form for every flagged squad member. Empty
    DataFrame (not an error) if fewer than 2 real gameweeks have been
    played yet this season -- the "2 consecutive gameweeks" bar genuinely
    can't be evaluated before then, so this correctly does nothing rather
    than guessing from 1 gameweek's data."""
    raw = _load_bootstrap()
    element_by_id = {p["id"]: p for p in raw["elements"]}
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    current_events = [e["id"] for e in raw["events"] if e.get("is_current")]
    current_gw = current_events[0] if current_events else 1
    if current_gw < 2:
        return pd.DataFrame(columns=["name", "position", "team", "minutes_last_2", "form"])

    rows = []
    for pid in squad_ids:
        player = element_by_id.get(pid)
        if player is None:
            continue
        if player["status"] != "a":
            continue  # already covered by the real injury/suspension check -- don't double-flag
        form = float(player.get("form") or 0)
        if form >= 2.0:
            continue  # real recent form is fine -- not a rotation-risk case
        try:
            summary = fpl_api.get_player_summary(pid)
            history = {h["round"]: h["minutes"] for h in summary.get("history", [])}
        except Exception:
            continue  # a real API failure for one player shouldn't break the whole check
        last_2_gws = [current_gw - 1, current_gw]
        minutes_last_2 = [history.get(gw, 0) for gw in last_2_gws]
        if all(m == 0 for m in minutes_last_2):
            rows.append({
                "name": f"{player['first_name']} {player['second_name']}",
                "position": _POSITION_MAP_APP[player["element_type"]],
                "team": team_by_id.get(player["team"]),
                "minutes_last_2": minutes_last_2,
                "form": form,
            })
    return pd.DataFrame(rows, columns=["name", "position", "team", "minutes_last_2", "form"])


@st.cache_data(ttl=60)
def premier_league_table(through_gw: int = None) -> pd.DataFrame:
    """The real Premier League table for the season in progress -- computed
    directly from fixtures.csv's own real team_h_score/team_a_score for
    every match that has an actual result recorded, not FPL's own strength
    ratings or any derived metric. Uses team_h_score.notna() (a real score
    has been recorded) rather than the 'finished' column, since 'finished'
    verifiably stays False on a played match until bonus points are fully
    locked in -- real final scores are already known well before that, so
    waiting on 'finished' would hide results for hours after a match
    actually ends.

    through_gw, if given, restricts to fixtures with event <= through_gw --
    used to compute the REAL table as it stood after an earlier gameweek
    (e.g. to diff table movement since last week in the PL Table tab),
    rather than only ever the current, all-played-matches table. None (the
    default) includes every played match regardless of gameweek, i.e. the
    current table.

    Returns team, played, won, drawn, lost, gf, ga, gd, points, sorted by
    points then goal difference descending -- the real, standard PL
    table-ordering rule."""
    fx = _load_fixtures_df()
    if fx.empty:
        return pd.DataFrame(columns=["team", "played", "won", "drawn", "lost", "gf", "ga", "gd", "points"])
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    played = fx[fx["team_h_score"].notna() & fx["team_a_score"].notna()]
    if through_gw is not None:
        played = played[played["event"] <= through_gw]

    stats = {tid: {"played": 0, "won": 0, "drawn": 0, "lost": 0, "gf": 0, "ga": 0} for tid in team_by_id}
    for _, row in played.iterrows():
        h, a = int(row["team_h"]), int(row["team_a"])
        hs, as_ = int(row["team_h_score"]), int(row["team_a_score"])
        for tid, gf, ga in ((h, hs, as_), (a, as_, hs)):
            stats[tid]["played"] += 1
            stats[tid]["gf"] += gf
            stats[tid]["ga"] += ga
            if gf > ga:
                stats[tid]["won"] += 1
            elif gf == ga:
                stats[tid]["drawn"] += 1
            else:
                stats[tid]["lost"] += 1

    rows = []
    for tid, s in stats.items():
        points = s["won"] * 3 + s["drawn"]
        rows.append({
            "team": team_by_id[tid],
            "played": s["played"], "won": s["won"], "drawn": s["drawn"], "lost": s["lost"],
            "gf": s["gf"], "ga": s["ga"], "gd": s["gf"] - s["ga"], "points": points,
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["points", "gd", "gf"], ascending=False).reset_index(drop=True)


@st.cache_data(ttl=60)
def premier_league_table_with_movement() -> pd.DataFrame:
    """premier_league_table()'s current table, with a real `movement`
    column added: each team's rank NOW minus their rank as of ONE gameweek
    earlier (both computed from the exact same real fixtures data via
    premier_league_table(through_gw=...), not a stored/guessed snapshot --
    genuinely re-derivable at any time from fixtures.csv alone). Positive
    movement means the team has risen that many places since last
    gameweek's table, negative means they've fallen, 0 means unchanged.

    Uses the real current gameweek (bootstrap's own is_current) as the
    reference point -- movement is null (not 0) for GW1, since there's no
    real "last gameweek" table to compare against yet, and for any team
    that didn't exist in the through_gw-1 table for some reason (shouldn't
    normally happen with a fixed 20-team league, but guarded rather than
    assumed)."""
    current = premier_league_table()
    if current.empty:
        return current.assign(movement=pd.Series(dtype="Int64"))

    raw = _load_bootstrap()
    current_events = [e["id"] for e in raw["events"] if e.get("is_current")]
    current_gw = current_events[0] if current_events else 1
    if current_gw <= 1:
        return current.assign(movement=pd.Series([None] * len(current), dtype="Int64"))

    previous = premier_league_table(through_gw=current_gw - 1)
    current = current.reset_index(drop=True)
    previous = previous.reset_index(drop=True)
    current_rank = {row["team"]: i + 1 for i, row in current.iterrows()}
    previous_rank = {row["team"]: i + 1 for i, row in previous.iterrows()}

    movement = []
    for team in current["team"]:
        prev = previous_rank.get(team)
        now = current_rank.get(team)
        movement.append((prev - now) if prev is not None and now is not None else None)
    current["movement"] = pd.array(movement, dtype="Int64")
    return current


@st.cache_data(ttl=60)
def team_insights(top_n: int = 5) -> dict:
    """Real, current-season team-level insights derived from
    premier_league_table()'s own gf/ga (no separate fixtures.csv read --
    reuses the same real computed table rather than duplicating the
    scoring logic). Returns a dict of DataFrames:

    - "best_attack": teams sorted by real goals scored (gf) descending.
    - "best_defense": teams sorted by real goals conceded (ga) ascending
      (fewest first -- the actual real defensive record, not goal
      difference, which best_attack/best_defense would otherwise conflate).
    - "most_owned_players": each team's single most-selected player
      (FPL's own real selected_by_percent), one row per team with at least
      one played minute -- a real, checkable "who's the team's most-picked
      asset" view, not a guess. Includes a real "ownership_swing_pct"
      column: this gameweek's real net transfer activity
      (transfers_in_event - transfers_out_event, both real FPL fields)
      divided by FPL's own real total_players count, expressed as a real
      +/- percentage-POINT change in ownership this gameweek -- FPL
      doesn't publish an ownership-delta field directly, so this is
      derived from two real fields it does publish, the same
      transfers_in_event/transfers_out_event pair likely_price_movers()
      already uses elsewhere, just expressed as an ownership swing instead
      of a raw transfer count. Resets each gameweek (not cumulative).
    - "overall_most_owned": the top players LEAGUE-WIDE by real
      selected_by_percent, regardless of team -- the same real field as
      above, just not limited to one-per-team.

    Empty DataFrames (not an error) if premier_league_table() has no
    results yet this season."""
    table = premier_league_table()
    if table.empty or table["played"].sum() == 0:
        empty_cols = {
            "best_attack": ["team", "played", "gf"],
            "best_defense": ["team", "played", "ga"],
            "most_owned_players": ["team", "name", "position", "selected_by_percent", "ownership_swing_pct"],
            "overall_most_owned": ["name", "position", "team", "selected_by_percent", "ownership_swing_pct"],
        }
        return {k: pd.DataFrame(columns=v) for k, v in empty_cols.items()}

    played_table = table[table["played"] > 0]
    best_attack = played_table[["team", "played", "gf"]].sort_values("gf", ascending=False).head(top_n).reset_index(drop=True)
    best_defense = played_table[["team", "played", "ga"]].sort_values("ga", ascending=True).head(top_n).reset_index(drop=True)

    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    total_players = raw.get("total_players") or 1  # guard against a real 0/missing value rather than dividing by zero

    rows = []
    for p in raw["elements"]:
        net_transfers = p["transfers_in_event"] - p["transfers_out_event"]
        rows.append({
            "team": team_by_id.get(p["team"]),
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "selected_by_percent": float(p["selected_by_percent"] or 0),
            "ownership_swing_pct": net_transfers / total_players * 100,
        })
    players_df = pd.DataFrame(rows)
    most_owned = (
        players_df.sort_values("selected_by_percent", ascending=False)
        .drop_duplicates("team", keep="first")
        .sort_values("selected_by_percent", ascending=False)
        .reset_index(drop=True)
    )
    overall_most_owned = (
        players_df[["name", "position", "team", "selected_by_percent", "ownership_swing_pct"]]
        .sort_values("selected_by_percent", ascending=False)
        .head(top_n * 2)
        .reset_index(drop=True)
    )

    return {
        "best_attack": best_attack,
        "best_defense": best_defense,
        "most_owned_players": most_owned,
        "overall_most_owned": overall_most_owned,
    }


@st.cache_data(ttl=60)
def gameweek_fixtures(gw: int) -> pd.DataFrame:
    """Every real fixture for ONE gameweek -- past (with real final/
    provisional scores) or future (no score yet), straight from
    fixtures.csv/the live fixtures API via _load_fixtures_df(). Unlike
    premier_league_table(), which aggregates across ALL played fixtures
    into a standings table, this returns the individual match list for a
    single specified gameweek -- the real per-match view a "Fixtures &
    Results" tab needs, not a table.

    Uses team_h_score/team_a_score.notna() (a real score has been
    recorded) rather than the 'finished' column to decide whether to show
    a real score or "not played yet" -- same reasoning as
    premier_league_table(): 'finished' stays False on a played match for
    hours after full time, until bonus points lock in, so waiting on it
    would hide an already-known real result.

    Returns team_h, team_a (real team names, not ids), team_h_score,
    team_a_score (None if not yet played), kickoff_time (FPL's own real
    ISO 8601 timestamp), difficulty_h, difficulty_a (FPL's own real 1-5
    ratings), sorted by real kickoff time. Empty DataFrame (not an error)
    if no fixtures data is available at all for this environment."""
    fx = _load_fixtures_df()
    if fx.empty:
        return pd.DataFrame(columns=["team_h", "team_a", "team_h_score", "team_a_score", "kickoff_time", "difficulty_h", "difficulty_a"])

    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    gw_fixtures = fx[fx["event"] == gw].sort_values("kickoff_time").copy()
    rows = []
    for _, row in gw_fixtures.iterrows():
        has_score = pd.notna(row["team_h_score"]) and pd.notna(row["team_a_score"])
        rows.append({
            "team_h": team_by_id.get(row["team_h"]),
            "team_a": team_by_id.get(row["team_a"]),
            "team_h_score": int(row["team_h_score"]) if has_score else None,
            "team_a_score": int(row["team_a_score"]) if has_score else None,
            "kickoff_time": row["kickoff_time"],
            "difficulty_h": int(row["team_h_difficulty"]) if pd.notna(row["team_h_difficulty"]) else None,
            "difficulty_a": int(row["team_a_difficulty"]) if pd.notna(row["team_a_difficulty"]) else None,
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=60)
def season_leaderboards(top_n: int = 10) -> dict:
    """Real, current 2026-27 season leaderboards -- every number here is a
    single FPL bootstrap-static field read directly, no derived/invented
    metric and no minimum-appearance cutoff (early in a season that would
    just as easily exclude a real 1-game leader as a fluke). Returns a dict
    of DataFrames, each with name/position/team/value columns:

    - "golden_boot": real goals_scored, most first.
    - "assists": real assists, most first.
    - "yellow_cards": real yellow_cards, most first.
    - "red_cards": real red_cards, most first (only includes players with
      at least 1 -- a red-card "leaderboard" full of zeroes isn't useful).
    - "defensive_contribution": FPL's own real defensive_contribution stat
      (the 2025-26+ DEFCON scoring category -- tackles+interceptions+
      clearances for defenders, ball recoveries+tackles+interceptions for
      mid/fwd -- read verbatim, not recomputed).
    - "mvp": real total_points leader -- deliberately the plain, already-
      trusted FPL number rather than a model-derived score, since a trained
      model would need real in-season signal this project doesn't have yet
      this early (same caveat already shown on the Transfers tab).
    - "in_form": FPL's own real `form` field (their published rolling
      average points over recent gameweeks, not this project's own
      recompute) -- the single number that actually separates players once
      several gameweeks exist, unlike season totals which barely
      differentiate after just 1-2 games. Same "no cutoff" reasoning as
      every other board here: early on, form and total_points will look
      similar, and that's a correct, honest reflection of there being only
      a handful of real gameweeks so far, not a bug to hide."""
    raw = _load_bootstrap()
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}

    rows = []
    for p in raw["elements"]:
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "goals_scored": p.get("goals_scored") or 0,
            "assists": p.get("assists") or 0,
            "yellow_cards": p.get("yellow_cards") or 0,
            "red_cards": p.get("red_cards") or 0,
            "defensive_contribution": p.get("defensive_contribution") or 0,
            "total_points": p.get("total_points") or 0,
            "form": float(p.get("form") or 0),
        })
    df = pd.DataFrame(rows)

    def _top(col, n=top_n, min_positive=True):
        d = df[df[col] > 0] if min_positive else df
        return (
            d[["name", "position", "team", col]]
            .rename(columns={col: "value"})
            .sort_values("value", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )

    return {
        "golden_boot": _top("goals_scored"),
        "assists": _top("assists"),
        "yellow_cards": _top("yellow_cards"),
        "red_cards": _top("red_cards"),
        "defensive_contribution": _top("defensive_contribution"),
        "mvp": _top("total_points"),
        "in_form": _top("form"),
    }


@st.cache_data(ttl=60)
def due_a_goal(min_minutes: int = 450, top_n: int = 15) -> tuple:
    """(DataFrame, note) -- "due a goal": players whose REAL goals+assists
    trail their EXPECTED goals+assists, most under-returning first.

    Every input is an FPL field read verbatim from bootstrap-static:
    `expected_goals`/`expected_assists` are FPL's own expected-goals model
    (not this project's recompute) and `goals_scored`/`assists` are the
    actual returns. The only thing computed here is the subtraction and
    the sort, so the caption can state the whole derivation in one line.

    Honest by construction, and the caller's caption repeats each point:

    - The delta is ACTUAL minus EXPECTED: negative = he has returned fewer
      goals+assists than the chances he has had are worth ("due"), positive
      = finishing above them. It is NOT a prediction that he scores next --
      finishing skill differs by player, and underperformance can persist
      for an entire season, so this is a signal to look at, never a
      transfer instruction.
    - `min_minutes` gates the board (450 = five full 90s) because xG is
      noisy over tiny samples and an ungated list would be topped by a
      two-game player; the note states the floor rather than letting the
      table imply it covers the whole league. Players with zero expected
      involvement are excluded too -- having created no chances means he
      is not "due" anything.
    - Returns (empty DataFrame, honest note) when bootstrap carries no
      expected-goals fields at all, so the tab degrades to a caption
      instead of raising."""
    raw = _load_bootstrap()
    if not raw or not raw.get("elements"):
        return pd.DataFrame(), "No bootstrap data available."
    probe = raw["elements"][0]
    if "expected_goals" not in probe or "expected_assists" not in probe:
        return pd.DataFrame(), (
            "This bootstrap snapshot carries no expected-goals fields, so "
            "an xG comparison would be invented rather than measured.")

    team_by_id = {t["id"]: t["name"] for t in raw.get("teams") or []}
    rows = []
    for p in raw["elements"]:
        minutes = p.get("minutes") or 0
        if minutes < min_minutes:
            continue
        xgi = float(p.get("expected_goals") or 0) + float(
            p.get("expected_assists") or 0)
        if xgi <= 0:
            continue  # no chances created: not "due" anything
        actual = (p.get("goals_scored") or 0) + (p.get("assists") or 0)
        rows.append({
            "name": f"{p['first_name']} {p['second_name']}",
            "position": _POSITION_MAP_APP[p["element_type"]],
            "team": team_by_id.get(p["team"]),
            "minutes": minutes,
            "expected": round(xgi, 2),
            "actual": actual,
            "delta": round(actual - xgi, 2),
        })

    if not rows:
        return pd.DataFrame(), (
            f"No player has reached {min_minutes} minutes with a "
            "chance created yet this season.")

    df = pd.DataFrame(rows).sort_values(
        ["delta", "minutes"], ascending=[True, False]).head(
        top_n).reset_index(drop=True)
    note = (f"{len(rows)} players have ≥{min_minutes} minutes and at least "
            f"one expected involvement; showing the {len(df)} most "
            "under-returning.")
    return df, note


@st.cache_data(ttl=60)
def player_season_stats(player_id: int) -> dict:
    """Every real, current 2026-27 SEASON-cumulative stat for one player,
    read verbatim from bootstrap-static (no per-gameweek recomputation --
    FPL already tracks these as running season totals). Returns an empty
    dict if the player id isn't found (shouldn't normally happen for a
    real squad member, but guarded rather than assumed).

    Deliberately includes DEFCON (`defensive_contribution`) alongside the
    more commonly-shown goals/assists/bonus -- the 2025-26+ scoring
    category is easy to overlook since it's newer than the rest, but it's
    real points on the board same as anything else here. Numeric-as-string
    fields FPL publishes that way (`ict_index`, `points_per_game`,
    `selected_by_percent`, `form`, `expected_goals`/`expected_assists`/
    `expected_goal_involvements`) are cast to float here so callers never
    have to remember which fields need that."""
    raw = _load_bootstrap()
    player = next((p for p in raw["elements"] if p["id"] == player_id), None)
    if player is None:
        return {}
    team_by_id = {t["id"]: t["name"] for t in raw["teams"]}
    return {
        "name": f"{player['first_name']} {player['second_name']}",
        "team": team_by_id.get(player["team"]),
        "position": _POSITION_MAP_APP[player["element_type"]],
        "cost": player["now_cost"] / 10.0,
        "minutes": player["minutes"],
        "starts": player["starts"],
        "total_points": player["total_points"],
        "points_per_game": float(player["points_per_game"] or 0),
        "goals_scored": player["goals_scored"],
        "assists": player["assists"],
        "expected_goals": float(player["expected_goals"] or 0),
        "expected_assists": float(player["expected_assists"] or 0),
        "expected_goal_involvements": float(player["expected_goal_involvements"] or 0),
        "clean_sheets": player["clean_sheets"],
        "goals_conceded": player["goals_conceded"],
        "defensive_contribution": player["defensive_contribution"],
        "bonus": player["bonus"],
        "bps": player["bps"],
        "yellow_cards": player["yellow_cards"],
        "red_cards": player["red_cards"],
        "saves": player["saves"],
        "ict_index": float(player["ict_index"] or 0),
        "form": float(player["form"] or 0),
        "selected_by_percent": float(player["selected_by_percent"] or 0),
        "status": player["status"],
        "news": player.get("news") or "",
    }


@st.cache_data(ttl=60)
def blank_double_gameweeks(upcoming_only: bool = True) -> tuple:
    """(rows, note) -- per gameweek, which real teams BLANK (no fixture at
    all that gameweek) and which DOUBLE (two or more), the two scheduling
    facts that drive chip timing and transfer planning.

    Detection is countable and unambiguous: group fixtures.csv by FPL's own
    `event` field, count each team's fixtures inside it, then compare that
    against the full 20-team list from bootstrap -- 0 fixtures = blank,
    2+ = double. Nothing is inferred from difficulty ratings or kickoff
    gaps, so there is no threshold to argue about.

    Honest by construction, and the caller's caption repeats each point:

    - FPL publishes a full, even season first (380 matches over 38
      gameweeks, every team once), and blanks/doubles only appear once
      fixtures get REARRANGED. Early in a season this therefore returns
      "none scheduled yet" -- which is the correct state, not missing
      data, and the note says so instead of rendering an empty table.
    - A gameweek with NO fixture rows at all is skipped rather than
      reported as "all 20 teams blank": with no rows there is nothing to
      count, and calling every team blank would be an inference the data
      does not support.
    - `upcoming_only` drops gameweeks whose fixtures have already kicked
      off, so the strip never re-litigates a blank that already happened.

    Returns ([], honest note) when no fixtures have been collected yet."""
    fx = _load_fixtures_df()
    if fx.empty or "event" not in fx.columns:
        return [], "No fixtures collected yet -- blanks and doubles cannot be detected."

    raw = _load_bootstrap()
    team_id_to_name = {t["id"]: t["name"] for t in raw.get("teams") or []}

    # FPL's own event column: matches not yet assigned to a gameweek carry
    # no event and are excluded (they belong to no GW, so they blank none).
    events = pd.to_numeric(fx.get("event"), errors="coerce")
    assigned = fx[events.notna()].copy()
    assigned["event"] = events.dropna().astype(int)

    if upcoming_only:
        kickoff = pd.to_datetime(assigned.get("kickoff_time"),
                                 utc=True, errors="coerce")
        assigned = assigned[kickoff > pd.Timestamp.now(tz="UTC")]

    rows = []
    for gw, group in assigned.groupby("event"):
        counts = pd.concat([group["team_h"], group["team_a"]]).value_counts()
        doubles = sorted(team_id_to_name[t] for t, n in counts.items() if n > 1)
        blanks = sorted(name for tid, name in team_id_to_name.items()
                        if counts.get(tid, 0) == 0)
        if not doubles and not blanks:
            continue
        rows.append({
            "gw": int(gw),
            "matches": int(len(group)),
            "doubles": doubles,
            "blanks": blanks,
        })
    rows.sort(key=lambda r: r["gw"])

    if not rows:
        note = ("No blank or double gameweeks scheduled yet — FPL's fixture "
                "list is currently even (every team plays once per "
                "gameweek). Blanks and doubles appear only once fixtures "
                "get rearranged; this updates as soon as they do.")
        return [], note

    n_blank = sum(len(r["blanks"]) for r in rows)
    n_double = sum(len(r["doubles"]) for r in rows)
    note = (f"{len(rows)} upcoming gameweek(s) affected: "
            f"{n_blank} blank team-slot(s), {n_double} double team-slot(s). "
            "Counts come from fixtures.csv grouped by FPL's own gameweek "
            "field; a gameweek with no fixtures at all is not counted as "
            "everybody blanking.")
    return rows, note


@st.cache_data(ttl=60)
def team_upcoming_fixtures(n_gws: int = 3) -> dict:
    """Each real Premier League team's next N gameweeks' opponents and FPL's
    own published fixture-difficulty rating (1-5, verified directly against
    fixtures.csv), for the season actually in progress. Returns
    {team_name: [{"gw": int, "opponent": str, "is_home": bool, "difficulty": int}, ...]}.

    "Upcoming" is determined from each fixture's real future kickoff time,
    rather than trusting the live bootstrap's sometimes-lagging current/next
    flags. This excludes a finished or already-started gameweek from player
    cards even while FPL still marks it current. If kickoff timestamps are
    unavailable, the bootstrap's current/next flags remain as a fallback.

    Returns an empty dict if no 2026-27 fixtures.csv has been collected yet
    in this environment (expected before the collector's first run)."""
    fx = _load_fixtures_df()
    if fx.empty:
        return {}

    raw = _load_bootstrap()
    team_id_to_name = {t["id"]: t["name"] for t in raw["teams"]}
    team_id_to_short = {t["id"]: t.get("short_name", t["name"]) for t in raw["teams"]}
    kickoff_times = pd.to_datetime(fx["kickoff_time"], utc=True, errors="coerce")
    upcoming = fx[kickoff_times > pd.Timestamp.now(tz="UTC")].sort_values("kickoff_time")
    if upcoming.empty:
        current_event = next((e for e in raw["events"] if e.get("is_current")), None)
        next_event = next((e for e in raw["events"] if e.get("is_next")), None)
        if current_event is not None and not current_event.get("finished"):
            first_upcoming_gw = current_event["id"]
        elif next_event is not None:
            first_upcoming_gw = next_event["id"]
        elif current_event is not None:
            first_upcoming_gw = current_event["id"] + 1
        else:
            first_upcoming_gw = 1
        upcoming = fx[fx["event"] >= first_upcoming_gw].sort_values("kickoff_time")
    upcoming = upcoming.head(n_gws * 10)

    result = {name: [] for name in team_id_to_name.values()}
    for _, row in upcoming.iterrows():
        if len(result.get(team_id_to_name.get(row["team_h"]), [])) < n_gws:
            home_name = team_id_to_name.get(row["team_h"])
            if home_name:
                result[home_name].append({
                    "gw": int(row["event"]), "opponent": team_id_to_name.get(row["team_a"]),
                    "opponent_short": team_id_to_short.get(row["team_a"]), "is_home": True,
                    "difficulty": int(row["team_h_difficulty"]), "kickoff_time": row.get("kickoff_time"),
                })
        if len(result.get(team_id_to_name.get(row["team_a"]), [])) < n_gws:
            away_name = team_id_to_name.get(row["team_a"])
            if away_name:
                result[away_name].append({
                    "gw": int(row["event"]), "opponent": team_id_to_name.get(row["team_h"]),
                    "opponent_short": team_id_to_short.get(row["team_h"]), "is_home": False,
                    "difficulty": int(row["team_a_difficulty"]), "kickoff_time": row.get("kickoff_time"),
                })
    return result


def average_fixture_difficulty(team: str, fixtures_by_team: dict) -> float:
    """Mean upcoming fixture difficulty for one team, from
    team_upcoming_fixtures()'s output -- a single number for quick sorting/
    comparison (e.g. "who has the easier run"). Returns None if that team
    has no upcoming fixtures data (shouldn't normally happen for a real
    Premier League team once fixtures.csv exists, but a promoted/relegated
    edge case or a blank gameweek could leave a team with fewer than
    expected)."""
    fixtures = fixtures_by_team.get(team, [])
    if not fixtures:
        return None
    return sum(f["difficulty"] for f in fixtures) / len(fixtures)


@st.cache_data(ttl=60)
def _team_name_to_badge_code() -> dict:
    """Team name (e.g. "Arsenal", the string every pool already carries as
    `team`) -> FPL's team `code` (e.g. 3), the id FPL's own real badge CDN
    uses: https://resources.premierleague.com/premierleague/badges/70/t{code}.png
    -- checked directly, returns a real 200 for Arsenal (t3) and Bournemouth
    (t91). Used as a fallback visual for a player with no headshot on FPL's
    CDN (confirmed some current signings genuinely have none yet -- a real
    403 from FPL's own servers, not a bug here), so the placeholder at least
    shows the player's real team instead of a blank box."""
    raw = _load_bootstrap()
    return {t["name"]: t["code"] for t in raw["teams"]}


# Real, well-known primary shirt colors for each of the 20 real 2026-27
# Premier League clubs (verified against the actual, current club list --
# see _team_name_to_badge_code()'s docstring for how that list itself is
# fetched live). NOT sourced from FPL's own API -- FPL's bootstrap-static
# has no team-color field at all, confirmed directly -- these are genuine
# public facts about each club's real identity, same category of "real,
# not invented" information as a club's real name, just not something
# this project's usual live-API-first pattern applies to since there's no
# live source for it. Used only as a decorative tint for a player's
# missing-photo fallback box (see _player_card_html) -- purely visual,
# never treated as FPL data or shown as if it came from the live API.
TEAM_PRIMARY_COLOR = {
    "Arsenal": "#EF0107", "Aston Villa": "#670E36", "Bournemouth": "#DA291C",
    "Brentford": "#E30613", "Brighton": "#0057B8", "Chelsea": "#034694",
    "Coventry City": "#78D0F7", "Crystal Palace": "#1B458F", "Everton": "#003399",
    "Fulham": "#000000", "Hull City": "#F18A01", "Ipswich Town": "#0044A9",
    "Leeds": "#FFFFFF", "Liverpool": "#C8102E", "Man City": "#6CABDD",
    "Man Utd": "#DA291C", "Newcastle": "#241F20", "Nott'm Forest": "#DD0000",
    "Spurs": "#132257", "Sunderland": "#EB172B",
}


def _player_card_html(row: pd.Series, badge_label: str = None, heat_fraction: float = None) -> str:
    """One player's shirt-style card: name, price, predicted points, and an
    optional corner badge (e.g. MVP / Player of the Week) for the single
    highest-predicted_points player in the squad.

    IMPORTANT: this is passed to st.markdown(unsafe_allow_html=True), which
    runs the string through Markdown parsing BEFORE rendering HTML -- Markdown
    treats 4+ leading spaces as a literal code block, so any indentation here
    (however readable in Python) prints as visible text on the page instead of
    rendering as HTML. Every line must start at column 0, no exceptions."""
    badge_html = (
        f'<div title="{badge_label}" style="position: absolute; top: -8px; right: -6px; '
        f'background: #ffb300; color: #1a1a1a; border-radius: 50%; width: 20px; height: 20px; '
        f'font-size: 12px; display: flex; align-items: center; justify-content: center; '
        f'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">⭐</div>'
    ) if badge_label else ""
    # FPL's own official Team of the Week flag (in_dreamteam) -- distinct from
    # the ⭐ MVP/POTW badge above (this project's OWN top-pick call, which can
    # only ever mark one player), since FPL's real Dream Team has up to 11
    # players and is a fact about that gameweek, not a recommendation. Only
    # present at all for live-collected gameweeks (see gw_pool's docstring) --
    # absent (not False) for historical seasons, so nothing is shown rather
    # than a wrong "not selected" implication for data that doesn't exist.
    dreamteam_html = (
        '<div title="FPL official Team of the Week pick" style="position: absolute; top: -8px; left: -6px; '
        'background: #2a9650; color: white; border-radius: 50%; width: 20px; height: 20px; '
        'font-size: 11px; display: flex; align-items: center; justify-content: center; '
        'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">✓</div>'
        if "in_dreamteam" in row.index and pd.notna(row["in_dreamteam"]) and row["in_dreamteam"] else ""
    )
    # points_per_game only exists on Team of the Season pool rows (see
    # season_pool) -- predicted_points there is already the real season/window
    # total (what selection is ranked on), so points_per_game (FPL's own rate
    # metric) is shown underneath as extra context, not a replacement label.
    is_season_pool = "points_per_game" in row.index
    # A live squad's bench/unused player who genuinely didn't get any
    # minutes shows a label instead of "0 pts" -- a bare 0 reads as a harsh/
    # unfair result for someone who simply wasn't selected to play. Split
    # into two real, distinct states using fixture_started (see
    # _team_fixture_started/build_live_squad_df) rather than one generic
    # label that would otherwise conflate them: "Not yet played" (their
    # team's real fixture hasn't kicked off yet this gameweek -- there's
    # still genuinely nothing to report) vs. "No game time" (their match
    # has started/finished and they simply weren't used). fixture_started
    # missing/None (unknown -- e.g. no fixtures data available) falls back
    # to the older, more conservative "No game time" wording rather than
    # guessing. Only applies to build_live_squad_df's real squads
    # (did_not_play column) -- optimizer-built squads never have this
    # column, so they keep showing a real points/predicted-points number.
    did_not_play = "did_not_play" in row.index and row["did_not_play"]
    if did_not_play:
        fixture_started = row.get("fixture_started") if "fixture_started" in row.index else None
        points_label = "Not yet played" if fixture_started is False else "No game time"
    elif is_season_pool:
        points_label = f'{row["predicted_points"]:.0f} pts'
    else:
        points_label = f'{row["predicted_points"]:.1f} pts'
    ppg_html = (
        f'<div style="font-size: 9.5px; color: #777; margin-top: 0px;">'
        f'{row["points_per_game"]:.1f} pts/game</div>'
        if is_season_pool and pd.notna(row["points_per_game"]) else ""
    )
    # scout_reasons only exists on Scout Picks pool rows (see
    # scout_picks_pool) -- a real, checkable reason (easy GW1 fixture vs a
    # verified promoted team, or confirmed set-piece duty) this project's own
    # boost was applied, shown as a hover tooltip since card space is tight.
    scout_html = (
        f'<div title="{row["scout_reasons"]}" style="position: absolute; bottom: -6px; right: -6px; '
        f'background: #1a1a1a; color: #ffb300; border-radius: 50%; width: 16px; height: 16px; '
        f'font-size: 10px; display: flex; align-items: center; justify-content: center; '
        f'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">🔍</div>'
        if "scout_reasons" in row.index and row["scout_reasons"] else ""
    )
    # Real, confirmed set-piece duty (FPL's own penalties_order == 1, see
    # build_live_squad_df) -- shares the bottom-right corner with scout_html
    # since the two never co-occur (scout_reasons only exists on the
    # now-removed Scout Picks pool; is_penalty_taker only on live squads).
    penalty_taker_html = (
        '<div title="Club\'s #1 penalty taker" style="position: absolute; bottom: -6px; right: -6px; '
        'background: #1a1a1a; color: #ffb300; border-radius: 50%; width: 16px; height: 16px; '
        'font-size: 10px; display: flex; align-items: center; justify-content: center; '
        'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">P</div>'
        if "is_penalty_taker" in row.index and row["is_penalty_taker"] else ""
    )
    # Real captain/vice-captain marker for a manager's own live squad (see
    # build_live_squad_df) -- distinct from the MVP ⭐ badge, which marks the
    # single highest-SCORING player, not necessarily who was actually made
    # captain (a captain can score 0 and still be captain).
    captain_html = (
        '<div title="Captain (points doubled)" style="position: absolute; bottom: -6px; left: -6px; '
        'background: #ffb300; color: #1a1a1a; border-radius: 50%; width: 18px; height: 18px; '
        'font-size: 11px; font-weight: 700; display: flex; align-items: center; justify-content: center; '
        'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">C</div>'
        if "is_captain" in row.index and row["is_captain"] else
        '<div title="Vice-captain" style="position: absolute; bottom: -6px; left: -6px; '
        'background: #d8dde3; color: #1a1a1a; border-radius: 50%; width: 18px; height: 18px; '
        'font-size: 10px; font-weight: 700; display: flex; align-items: center; justify-content: center; '
        'box-shadow: 0 1px 3px rgba(0,0,0,0.4);">VC</div>'
        if "is_vice_captain" in row.index and row["is_vice_captain"] else ""
    )
    # Real FPL player headshot -- checked directly against the live CDN:
    # https://resources.premierleague.com/premierleague/photos/players/110x140/p{code}.png
    # returns 200 for a real player code (confirmed with Raya, code 154561),
    # a genuine 220x280 PNG (2x the "110x140" the URL implies) -- checked
    # PIXEL DIMENSIONS directly from the file header, not assumed. A player
    # with no real photo on FPL's CDN gets a 403, not a 404 or placeholder
    # image, confirmed directly against a fabricated player code -- genuinely
    # missing for some current signings (e.g. Adrien Truffert, Enzo Le Fée
    # both 403 at every resolution checked), not something wrong on this
    # project's end.
    #
    # `onerror` (a JS event handler) turned out to NOT fire reliably through
    # Streamlit's sanitized st.markdown(unsafe_allow_html=True) rendering --
    # broken photos were showing the browser's ugly broken-image icon
    # instead of being hidden. Fixed with a CSS-only approach instead: a
    # wrapping div carries a fallback BEHIND the image via CSS
    # background-image (the player's real team badge, also from FPL's own
    # CDN -- checked directly, t{code}.png returns 200 for Arsenal/
    # Bournemouth), and object-fit: contain (not cover, which was cropping
    # heads off at a mismatched box height -- the box was 52px tall against
    # a photo shaped roughly 5:6.4) at a box matched to the real aspect
    # ratio means the whole photo fits inside its box without distortion or
    # crop. A failed <img> renders with no visible content of its own, so
    # the wrapping div's own background-image shows through automatically
    # -- no JS needed, and the fallback is the player's correct real team,
    # not a generic gray box.
    photo_code = row["player_code"] if "player_code" in row.index and pd.notna(row.get("player_code")) else row["player_id"]
    team_code = _team_name_to_badge_code().get(row["team"])
    badge_fallback_css = (
        f'background-image: url(https://resources.premierleague.com/premierleague/badges/70/t{team_code}.png); '
        f'background-size: 44px; background-repeat: no-repeat; background-position: center;'
        if team_code else ""
    )
    # A flat neutral gray (#d8dde3) reads the same for every club, which
    # looked out of place next to the rest of the app's team-aware styling
    # (fixtures already color-code by real difficulty, etc.). Tinted to
    # each team's own real primary shirt color instead (TEAM_PRIMARY_COLOR
    # -- see that table's own docstring for why this one value isn't
    # sourced from FPL's API) at a light 12% mix over white, so the real
    # team badge drawn on top (badge_fallback_css above) stays fully
    # legible rather than getting lost against a saturated background.
    team_color = TEAM_PRIMARY_COLOR.get(row["team"], "#d8dde3")
    # Two background-color declarations in a row: the plain neutral gray
    # first (a real, always-valid fallback for a browser too old to
    # understand color-mix()), then the color-mix() version -- CSS applies
    # the LAST valid declaration for a property, and silently ignores an
    # entire declaration whose value it doesn't understand, so an old
    # browser correctly keeps the plain gray instead of ending up with no
    # background color at all.
    fallback_bg = f'background-color: #d8dde3; background-color: color-mix(in srgb, {team_color} 12%, #d8dde3);'
    img_html = (
        f'<div style="width: 100%; height: 68px; {fallback_bg} {badge_fallback_css} '
        f'border-radius: 6px; margin-bottom: 2px; overflow: hidden;">'
        f'<img src="https://resources.premierleague.com/premierleague/photos/players/110x140/p{photo_code}.png" '
        f'style="width: 100%; height: 100%; object-fit: contain;" loading="lazy" />'
        f'</div>'
    )
    # Real upcoming-fixture strip -- only present when the caller has
    # attached a `next_fixtures` column (a list of team_upcoming_fixtures()
    # entries for this player's team), which links this card into the SAME
    # real fixture-difficulty data Transfers now uses to gate suggestions
    # (see optimize_transfers' fixture-adjustment in app.py), rather than
    # being a separate, disconnected display. FPL's own 1 (easiest) - 5
    # (hardest) rating, color-coded the same way FPL's own site does
    # (green=easy, red=hard) so it reads instantly without a legend.
    DIFFICULTY_COLORS = {1: "#2a9650", 2: "#6cbf5a", 3: "#e8c547", 4: "#e0793a", 5: "#c83232"}
    fixtures_html = ""
    if "next_fixtures" in row.index and row["next_fixtures"]:
        def _fixture_title(f):
            kickoff = pd.to_datetime(f.get("kickoff_time"), utc=True, errors="coerce")
            kickoff_label = kickoff.strftime("%a %d %b, %H:%M UTC") if pd.notna(kickoff) else "Kickoff TBC"
            return (f'GW{f["gw"]} · {"vs" if f["is_home"] else "@"} {f["opponent"]} · '
                    f'Difficulty {f["difficulty"]} · {kickoff_label}')

        chips = "".join(
            f'<span title="{_fixture_title(f)}" style="display: inline-block; width: 24px; '
            f'height: 27px; line-height: 9px; border-radius: 3px; '
            f'background: {DIFFICULTY_COLORS.get(f["difficulty"], "#999")}; color: white; '
            f'font-size: 7px; font-weight: 700; margin: 0 1px; padding-top: 2px; '
            f'{"box-shadow: 0 0 0 2px #1a1a1a;" if index == 0 else ""}">'
            f'<span style="display: block;">GW{f["gw"]}</span>'
            f'<span style="display: block;">{f.get("opponent_short", f["opponent"][:3]).upper()}</span>'
            f'<span style="display: block;">{f["difficulty"]}</span></span>'
            for index, f in enumerate(row["next_fixtures"])
        )
        fixtures_html = f'<div style="margin-top: 3px;">{chips}</div>'
    # Real per-gameweek stat breakdown (this specific gameweek, only present
    # on a live squad's build_live_squad_df row -- an optimizer-built squad
    # has no single-gameweek minutes/goals/assists/bonus to show) and real
    # SEASON-cumulative stats (player_season_stats(), 60s-ttl live data),
    # each built as a REAL HTML row rather than a single joined text string.
    # A native browser `title` attribute was tried first, but title-attribute
    # line-break rendering (via \n or the &#10; entity) is NOT reliable
    # across real browsers -- confirmed directly: it rendered as a literal
    # "||" separator instead of a line break for the user. A genuine
    # CSS-only tooltip (a hidden child div shown via :hover, styled in
    # inject_shared_css's .fpl-stats-tooltip rules) guarantees each stat
    # section renders on its own real line in every browser, since it's
    # actual HTML block layout, not a single attribute string.
    gw_rows_html = ""
    if "minutes_played" in row.index and pd.notna(row.get("minutes_played")):
        bonus = row.get("bonus")
        bonus_text = f"Bonus {int(bonus)}" if pd.notna(bonus) else "Bonus not yet calculated"
        gw_rows_html = (
            '<div class="fpl-tooltip-heading">This gameweek</div>'
            f'<div>Minutes {int(row["minutes_played"])} · Goals {int(row.get("goals_scored") or 0)} · '
            f'Assists {int(row.get("assists") or 0)}</div>'
            f'<div>GW points {int(row.get("gw_total_points") or 0)} · {bonus_text}</div>'
        )
    season_rows_html = ""
    if "player_id" in row.index and pd.notna(row.get("player_id")):
        season = player_season_stats(int(row["player_id"]))
        if season:
            season_rows_html = (
                '<div class="fpl-tooltip-heading">Season so far</div>'
                f'<div>Points {season["total_points"]} · Minutes {season["minutes"]} · '
                f'Goals {season["goals_scored"]} · Assists {season["assists"]}</div>'
                f'<div>DEFCON {season["defensive_contribution"]} · Bonus {season["bonus"]} · '
                f'Yellow/Red {season["yellow_cards"]}/{season["red_cards"]}</div>'
                f'<div>xG {season["expected_goals"]:.1f} · xA {season["expected_assists"]:.1f}</div>'
            )
    tooltip_html = (
        f'<div class="fpl-tooltip-content">{gw_rows_html}{season_rows_html}</div>'
        if (gw_rows_html or season_rows_html) else ""
    )
    tooltip_wrapper_class = " fpl-has-tooltip" if tooltip_html else ""
    # Captain gets a gold ring on top of the C badge (Muse #18 pitch view):
    # visible at a glance even for color-blind-unfriendly screens.
    is_captain_row = "is_captain" in row.index and bool(row["is_captain"])
    card_shadow = (
        "box-shadow: 0 0 0 3px #ffb300, 0 2px 6px rgba(0,0,0,0.35);"
        if is_captain_row else
        "box-shadow: 0 2px 6px rgba(0,0,0,0.25);"
    )
    # xP heat strip (Muse #18): a thin bar under the points label whose
    # green intensity/width scales with this player's predicted_points
    # relative to the squad's best (heat_fraction supplied by render_pitch).
    heat_html = ""
    if heat_fraction is not None:
        frac = max(0.0, min(1.0, float(heat_fraction)))
        width_pct = int(round(frac * 100))
        alpha = round(0.18 + 0.62 * frac, 2)
        heat_html = (
            f'<div title="xP heat: {width_pct}% of squad best" '
            f'style="height: 5px; border-radius: 3px; margin-top: 3px; '
            f'background: rgba(42,150,80,0.12); overflow: hidden;">'
            f'<div style="height: 100%; width: {width_pct}%; '
            f'background: rgba(42,150,80,{alpha});"></div></div>'
        )
    return (
        f'<div class="fpl-player-card{tooltip_wrapper_class}" style="position: relative; background: rgba(255,255,255,0.94); '
        f'border-radius: 8px; padding: 6px 8px; min-width: 92px; max-width: 118px; text-align: center; '
        f'{card_shadow} font-family: sans-serif;">'
        f'{badge_html}'
        f'{dreamteam_html}'
        f'{scout_html}'
        f'{penalty_taker_html}'
        f'{captain_html}'
        f'{img_html}'
        f'<div style="font-weight: 600; font-size: 12px; color: #1a1a1a; line-height: 1.2; '
        f'white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{row["name"]}</div>'
        f'<div style="font-size: 10.5px; color: #555; margin-top: 2px;">£{row["cost"]:.1f}m</div>'
        f'<div style="font-size: 11px; color: #0a6b2f; font-weight: 700; margin-top: 1px;">'
        f'{points_label}</div>'
        f'{heat_html}'
        f'{ppg_html}'
        f'{fixtures_html}'
        f'{tooltip_html}'
        f'</div>'
    )


def render_pitch(squad: pd.DataFrame, top_player_badge: str = None) -> None:
    """A real FPL-style pitch layout: starting XI positioned by row (GK at the
    back, then DEF/MID/FWD moving up the pitch, formation read directly from
    the squad rather than assumed), with the 4 bench players shown below in
    their own strip.

    top_player_badge, if given, is the label ("MVP" for a full-season pool,
    "Player of the Week" for a single-gameweek pool) shown on the single
    highest-predicted_points player in the squad -- the badge's meaning
    depends on what predicted_points means for that pool, so the caller
    (which knows which Squad Builder mode built this squad) decides the label
    rather than this function guessing from the data alone.

    IMPORTANT: every line of HTML built here must start at column 0 -- see
    _player_card_html's docstring for why (Markdown-then-HTML rendering via
    st.markdown(unsafe_allow_html=True) treats indentation as a code block)."""
    starters = squad[squad["in_starting_xi"]]
    bench = squad[~squad["in_starting_xi"]]

    top_player_id = squad.loc[squad["predicted_points"].idxmax(), "player_id"] if top_player_badge and len(squad) else None

    # xP heat (Muse #18): each player's predicted_points relative to the
    # squad's best, clamped to [0, 1]; None when the column is absent.
    heat_max = None
    if "predicted_points" in squad.columns and len(squad):
        try:
            heat_max = float(pd.to_numeric(squad["predicted_points"], errors="coerce").max())
        except (TypeError, ValueError):
            heat_max = None

    def _card(row):
        badge = top_player_badge if row["player_id"] == top_player_id else None
        heat = None
        if heat_max:
            try:
                heat = max(0.0, min(1.0, float(row["predicted_points"]) / heat_max))
            except (TypeError, ValueError, KeyError):
                heat = None
        return _player_card_html(row, badge, heat_fraction=heat)

    rows_html = ""
    for pos in ["GK", "DEF", "MID", "FWD"]:
        pos_players = starters[starters["position"] == pos]
        if pos_players.empty:
            continue
        cards = "".join(_card(r) for _, r in pos_players.iterrows())
        rows_html += (
            '<div style="display: flex; justify-content: center; gap: 14px; '
            f'margin: 14px 0; flex-wrap: wrap;">{cards}</div>'
        )

    formation = "-".join(
        str((starters["position"] == pos).sum()) for pos in ["DEF", "MID", "FWD"]
    )

    bench_cards = "".join(_card(r) for _, r in bench.iterrows())

    # Real football-pitch field markings, drawn entirely with CSS gradients
    # layered via background-image (no extra DOM elements, so this stays a
    # single-line HTML string -- see this function's docstring on why).
    # A center circle (radial-gradient ring), a halfway line, and two
    # penalty-box outlines (top/bottom) turn the previous flat green
    # rectangle into something that actually reads as a pitch at a glance.
    pitch_markings = (
        "radial-gradient(circle at 50% 50%, transparent 34px, rgba(255,255,255,0.35) 35px, "
        "rgba(255,255,255,0.35) 36px, transparent 37px), "
        "linear-gradient(rgba(255,255,255,0.35), rgba(255,255,255,0.35)) 0 50% / 100% 2px no-repeat, "
        "linear-gradient(rgba(255,255,255,0.35), rgba(255,255,255,0.35)) 0 0 / 2px 100% no-repeat, "
        "linear-gradient(rgba(255,255,255,0.35), rgba(255,255,255,0.35)) 100% 0 / 2px 100% no-repeat, "
        "linear-gradient(rgba(255,255,255,0.3), rgba(255,255,255,0.3)) 30% 0 / 40% 40px no-repeat, "
        "linear-gradient(rgba(255,255,255,0.3), rgba(255,255,255,0.3)) 30% 100% / 40% 40px no-repeat"
    )
    pitch_html = (
        f'<div class="fpl-pitch" style="background: linear-gradient(180deg, #1f7a3f 0%, #2a9650 50%, '
        f'#1f7a3f 100%), {pitch_markings}; background-blend-mode: normal; '
        f'border-radius: 12px; padding: 20px 12px; margin-top: 8px; '
        f'border: 2px solid rgba(255,255,255,0.3); position: relative;">'
        '<div style="text-align: center; color: white; font-size: 12px; opacity: 0.9; '
        'margin-bottom: 8px; font-family: sans-serif; letter-spacing: 0.5px; font-weight: 700; '
        'text-shadow: 0 1px 2px rgba(0,0,0,0.3); position: relative; z-index: 1;">'
        f'⚽ FORMATION {formation}</div>'
        f'<div style="position: relative; z-index: 1;">{rows_html}</div>'
        '</div>'
        '<div class="fpl-bench" style="background: linear-gradient(160deg, rgba(26,26,26,0.96), rgba(42,21,64,0.9)); '
        'border-radius: 10px; padding: 14px 12px; margin-top: 10px; '
        'border: 1px solid rgba(90,60,180,0.25);">'
        '<div style="text-align: center; color: #ccc; font-size: 11px; margin-bottom: 8px; '
        'font-family: sans-serif; letter-spacing: 0.5px; font-weight: 700;">🪑 BENCH</div>'
        '<div style="display: flex; justify-content: center; gap: 14px; flex-wrap: wrap;">'
        f'{bench_cards}'
        '</div>'
        '</div>'
    )
    st.markdown(pitch_html, unsafe_allow_html=True)


def inject_shared_css() -> None:
    """Scoped visual styling only -- no logic here. Colors match the pitch
    view's own green (see render_pitch) so the two don't clash, plus FPL's
    own purple as an accent (their real brand color, not invented). Kept to
    CSS only, no custom components, so it degrades gracefully if Streamlit's
    internal class names shift in a future version -- worst case it looks
    like plain Streamlit.

    Called once per page (each page calls this itself, right after its own
    st.set_page_config) rather than once globally, since st.set_page_config
    must be the first Streamlit call on each page and this must run after it.

    IMPORTANT: does NOT hardcode .stApp's background -- an earlier version of
    this forced a dark background unconditionally, which broke the experience
    for anyone using Streamlit's light theme (metric-card gradients tuned for
    dark also looked washed out on light). Every color below is deliberately
    translucent (rgba with a low alpha) or white-text-on-a-solid-gradient
    (app-hero, which is a fixed-color element by design, same as the pitch
    view), so it reads correctly against BOTH themes rather than assuming one."""
    st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Sora:wght@600;700;800&display=swap');

    /* ---- FPL brand tokens, defined once --------------------------------
       Purple and green are FPL's own brand pair (their site uses both),
       with their cyan and pink as secondary marks. Every rule below reads
       these instead of inventing another violet, so the palette stays one
       identity rather than several near-misses. */
    :root {
        --fpl-purple: #37003C;
        --fpl-violet: #5a3cb4;
        --fpl-green: #2a9650;
        --fpl-cyan: #04BFC7;
        --fpl-pink: #E90052;
    }

    html, body, [class*="css"] { font-family: "Manrope", "Segoe UI", Roboto, sans-serif; }
    h1, h2, h3, h4 { font-family: "Sora", "Segoe UI", Roboto, sans-serif; letter-spacing: -0.01em; }

    /* ---- Metric cards: glassy, gradient-bordered, lift on hover ---- */
    div[data-testid="stMetric"] {
        background: linear-gradient(160deg, rgba(42,150,80,0.16), rgba(90,60,180,0.10));
        border: 1px solid rgba(90,60,180,0.35);
        border-radius: 14px;
        padding: 14px 16px 10px 16px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.10);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(90,60,180,0.20);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.78rem; opacity: 0.75; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    div[data-testid="stMetricValue"] { font-family: "Sora", sans-serif; font-weight: 800; }

    /* ---- Tabs: pill-style, colored active state ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: none;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 8px 20px;
        font-weight: 600;
        background: rgba(127,127,127,0.08);
        border: 1px solid transparent;
        transition: background 0.15s ease, border-color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(55,0,60,0.10);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, var(--fpl-green), var(--fpl-purple)) !important;
        border-color: transparent !important;
    }
    .stTabs [aria-selected="true"] p {
        color: white !important;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }

    /* ---- Hero banner ---- */
    .app-hero {
        /* Pitch green -> FPL purple: the app's two halves of identity in
           one banner. */
        background: linear-gradient(120deg, #1f7a3f 0%, #2a9650 45%, var(--fpl-purple) 125%);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px rgba(42,150,80,0.25);
        position: relative;
        overflow: hidden;
    }
    .app-hero::after {
        content: "";
        position: absolute;
        top: -40%; right: -10%;
        width: 260px; height: 260px;
        background: radial-gradient(circle, rgba(255,255,255,0.16), transparent 70%);
        pointer-events: none;
    }
    /* Pitch markings, pure CSS: mowing stripes across the banner and a
       centre circle + spot at its right, with the halfway line drawn in two
       segments so it stops at the circle exactly like a real pitch. */
    .app-hero::before {
        content: "";
        position: absolute;
        inset: 0;
        pointer-events: none;
        background-image:
            radial-gradient(circle, rgba(255,255,255,0.25) 2px, transparent 3px),
            radial-gradient(circle, transparent 56px, rgba(255,255,255,0.13) 57px,
                rgba(255,255,255,0.13) 59px, transparent 60px),
            linear-gradient(rgba(255,255,255,0.13), rgba(255,255,255,0.13)),
            linear-gradient(rgba(255,255,255,0.13), rgba(255,255,255,0.13)),
            repeating-linear-gradient(90deg,
                rgba(255,255,255,0.035) 0 90px, transparent 90px 180px);
        background-repeat: no-repeat;
        background-position:
            calc(100% - 120px) 50%,
            calc(100% - 120px) 50%,
            calc(100% - 121px) 0,
            calc(100% - 121px) 100%,
            0 0;
        background-size:
            10px 10px,
            124px 124px,
            2px calc(50% - 60px),
            2px calc(50% - 60px),
            100% 100%;
    }
    .app-hero h1 {
        color: white;
        margin: 0 0 8px 0;
        font-size: 2.1rem;
        font-weight: 800;
    }
    .app-hero p {
        color: rgba(255,255,255,0.92);
        margin: 0;
        font-size: 0.98rem;
        max-width: 640px;
    }

    /* The pitch stays readable on narrow screens; the bench scrolls instead
       of compressing player names and fixture context into illegible cards. */
    @media (max-width: 640px) {
        .app-hero { padding: 20px; }
        .app-hero h1 { font-size: 1.55rem; }
        .fpl-pitch { padding: 12px 4px !important; }
        .fpl-player-card { min-width: 74px !important; max-width: 82px !important; padding: 5px !important; }
        .fpl-player-card img { height: 54px !important; }
        .fpl-bench > div:last-child { justify-content: flex-start !important; flex-wrap: nowrap !important; overflow-x: auto; padding: 3px 2px 8px; }
    }

    /* ---- Section cards / expanders ---- */
    .section-card {
        background: rgba(127,127,127,0.06);
        border: 1px solid rgba(127,127,127,0.15);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
        transition: border-color 0.15s ease;
    }
    .section-card:hover { border-color: rgba(90,60,180,0.35); }

    div[data-testid="stExpander"] {
        border-radius: 12px;
        border: 1px solid rgba(127,127,127,0.18);
        overflow: hidden;
    }
    div[data-testid="stExpander"] summary {
        font-weight: 600;
    }

    /* ---- Buttons ---- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 999px;
        font-weight: 700;
        border: none;
        background: linear-gradient(120deg, var(--fpl-green), var(--fpl-purple));
        color: white;
        padding: 0.5em 1.4em;
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(90,60,180,0.35);
        color: white;
    }

    /* ---- Dataframes: rounder, less spreadsheet-y ----
       A colored HEADER-ROW tint (to visually tie Season Insights/PL
       Table/Price Changes' tables into the same purple/green palette as
       the rest of the app) was considered and confirmed NOT achievable
       here: st.dataframe renders via glide-data-grid, a canvas-drawn
       grid, not real DOM <thead>/<tr> elements -- there is no CSS
       selector or Streamlit column_config/Styler API that reaches inside
       a canvas element's own header row. The container-level styling
       below (rounded corners, border) is the real achievable ceiling for
       this component without replacing st.dataframe with custom HTML
       tables everywhere, a much larger rewrite that would trade away
       real sorting/resizing/scroll performance for a header-color tint. */
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(127,127,127,0.15);
    }

    /* ---- Player cards (see _player_card_html): entrance + hover lift ---- */
    @keyframes fpl-card-in {
        from { opacity: 0; transform: translateY(10px) scale(0.97); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .fpl-player-card {
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        animation: fpl-card-in 0.35s ease both;
    }
    .fpl-player-card:hover {
        transform: translateY(-4px) scale(1.03);
        box-shadow: 0 12px 24px rgba(90,60,180,0.30);
        z-index: 2;
    }
    /* stagger up to the first 20 cards on a row so they don't all pop at once */
    div[data-testid="column"]:nth-child(1) .fpl-player-card { animation-delay: 0.00s; }
    div[data-testid="column"]:nth-child(2) .fpl-player-card { animation-delay: 0.03s; }
    div[data-testid="column"]:nth-child(3) .fpl-player-card { animation-delay: 0.06s; }
    div[data-testid="column"]:nth-child(4) .fpl-player-card { animation-delay: 0.09s; }
    div[data-testid="column"]:nth-child(5) .fpl-player-card { animation-delay: 0.12s; }
    div[data-testid="column"]:nth-child(6) .fpl-player-card { animation-delay: 0.15s; }
    div[data-testid="column"]:nth-child(7) .fpl-player-card { animation-delay: 0.18s; }
    div[data-testid="column"]:nth-child(8) .fpl-player-card { animation-delay: 0.21s; }
    div[data-testid="column"]:nth-child(9) .fpl-player-card { animation-delay: 0.24s; }
    div[data-testid="column"]:nth-child(10) .fpl-player-card { animation-delay: 0.27s; }
    div[data-testid="column"]:nth-child(11) .fpl-player-card { animation-delay: 0.30s; }

    /* ---- Player card stat tooltip: real CSS hover, not a native title
       attribute -- title-attribute line breaks (via \n or &#10;) aren't
       reliably rendered across real browsers (confirmed directly: showed
       as a literal "||" instead of separate lines), so this uses genuine
       HTML block layout instead, guaranteeing each stat section renders on
       its own line everywhere. Hidden by default, shown on hover with a
       short delay-free fade so it doesn't flicker on a quick mouse pass. */
    .fpl-has-tooltip { overflow: visible; }
    .fpl-tooltip-content {
        display: none;
        position: absolute;
        bottom: calc(100% + 8px);
        left: 50%;
        transform: translateX(-50%);
        background: #1a1a1a;
        color: #f0f0f0;
        border-radius: 8px;
        padding: 8px 10px;
        font-size: 10.5px;
        line-height: 1.5;
        text-align: left;
        white-space: nowrap;
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
        z-index: 10;
    }
    .fpl-tooltip-content::after {
        content: "";
        position: absolute;
        top: 100%;
        left: 50%;
        transform: translateX(-50%);
        border: 6px solid transparent;
        border-top-color: #1a1a1a;
    }
    .fpl-tooltip-heading {
        font-weight: 700;
        color: #ffb300;
        margin-top: 4px;
    }
    .fpl-tooltip-heading:first-child { margin-top: 0; }
    .fpl-has-tooltip:hover .fpl-tooltip-content { display: block; }

    /* ---- Hero: subtle shimmer sweep, not distracting ---- */
    @keyframes fpl-hero-shimmer {
        0% { transform: translateX(-30%) translateY(-30%) rotate(0deg); }
        100% { transform: translateX(-30%) translateY(-30%) rotate(360deg); }
    }
    .app-hero::after { animation: fpl-hero-shimmer 18s linear infinite; }

    /* ---- Whole-page fade-in on load ---- */
    @keyframes fpl-fade-in { from { opacity: 0; } to { opacity: 1; } }
    section[data-testid="stMain"] { animation: fpl-fade-in 0.4s ease both; }

    /* ---- Tabs: smooth underline-free active swap already handled above;
       add a quick scale pulse when a tab becomes active ---- */
    @keyframes fpl-tab-pop { 0% { transform: scale(0.94); } 100% { transform: scale(1); } }
    .stTabs [aria-selected="true"] { animation: fpl-tab-pop 0.2s ease both; }

    /* ---- Metrics: gentle rise-in ---- */
    @keyframes fpl-metric-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
    div[data-testid="stMetric"] { animation: fpl-metric-in 0.3s ease both; }

    /* ---- Buttons: press feedback ---- */
    .stButton > button:active, .stDownloadButton > button:active {
        transform: translateY(0) scale(0.97);
    }

    /* ---- Sidebar: subtle depth so it doesn't read as flat admin nav ----
       A gentle gradient wash (same green/purple pair as the hero banner
       and metric cards, at low opacity so it works on both themes) ties
       the sidebar into the rest of the app's palette instead of sitting
       as a bare, undecorated strip -- content itself moved from a static
       pipeline description to a real live summary (see render_sidebar's
       own docstring for that change). */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(127,127,127,0.15);
        background-image: linear-gradient(180deg, rgba(42,150,80,0.06), rgba(90,60,180,0.05) 40%, transparent 70%);
    }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        padding: 10px 12px 8px 12px;
    }

    /* ---- Decision bar: GW pill + real deadline countdown (app.py's
           _render_next_gameweek_anchor) ---- */
    .fpl-deadline-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px 18px;
        background: rgba(127,127,127,0.06);
        border: 1px solid rgba(127,127,127,0.18);
        border-radius: 14px;
        padding: 10px 16px;
        margin: 4px 0 16px 0;
        font-size: 0.92rem;
        font-weight: 600;
    }
    .fpl-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        border-radius: 999px;
        padding: 4px 14px;
        font-size: 0.8rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: white;
    }
    .fpl-pill-gw { background: linear-gradient(120deg, var(--fpl-green), var(--fpl-purple)); }
    /* FPL's own pink for the live state: their brand uses it for urgency,
       and it stays distinct from the red 'hit' chip below (which is a
       cost, not a brand mark). */
    .fpl-pill-live { background: rgba(233,0,82,0.92); }
    .fpl-deadline-count { font-family: "Sora", sans-serif; font-weight: 700; }
    .fpl-deadline-hint { opacity: 0.7; font-weight: 500; font-size: 0.85rem; }
    @keyframes fpl-live-pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.3; transform: scale(0.7); }
    }
    .fpl-live-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: white;
        animation: fpl-live-pulse 1.1s ease-in-out infinite;
    }

    /* ---- Transfer proposal state chips (Free / Hit / Unlimited + net) ----
           Solid-color badges on white text: fixed colors read correctly on
           BOTH Streamlit themes, same approach as the difficulty chips. */
    .fpl-chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 12px 0; }
    .fpl-state-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 5px 14px;
        font-size: 0.82rem;
        font-weight: 800;
        color: white;
    }
    .fpl-state-chip.is-free { background: #2a9650; }
    .fpl-state-chip.is-hit { background: #c83232; }
    .fpl-state-chip.is-unlimited { background: linear-gradient(120deg, #5a3cb4, #7d3cb4); }
    .fpl-state-chip.is-up { background: rgba(42,150,80,0.92); }
    .fpl-state-chip.is-down { background: rgba(200,50,50,0.92); }

    /* ---- Transfer proposal cards: OUT side -> delta -> IN side ---- */
    .fpl-transfer-card {
        display: flex;
        align-items: stretch;
        gap: 10px;
        background: rgba(127,127,127,0.05);
        border: 1px solid rgba(127,127,127,0.16);
        border-radius: 14px;
        padding: 12px 14px;
        margin-bottom: 10px;
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
        animation: fpl-card-in 0.35s ease both;
    }
    .fpl-transfer-card:hover {
        transform: translateY(-2px);
        border-color: rgba(90,60,180,0.35);
        box-shadow: 0 8px 20px rgba(90,60,180,0.18);
    }
    .fpl-tr-side { flex: 1; border-radius: 10px; padding: 10px 12px; min-width: 0; }
    .fpl-tr-side.fpl-tr-out { background: rgba(200,50,50,0.10); }
    .fpl-tr-side.fpl-tr-in { background: rgba(42,150,80,0.10); }
    .fpl-tr-tag {
        display: inline-block; border-radius: 6px; padding: 1px 8px;
        font-size: 0.68rem; font-weight: 800; letter-spacing: 0.08em; color: white;
    }
    .fpl-tr-out .fpl-tr-tag { background: #c83232; }
    .fpl-tr-in .fpl-tr-tag { background: #2a9650; }
    .fpl-tr-name { font-family: "Sora", sans-serif; font-weight: 700; font-size: 1.02rem; margin-top: 6px; }
    .fpl-tr-meta { font-size: 0.8rem; opacity: 0.75; margin-top: 1px; }
    .fpl-tr-xp { font-size: 0.85rem; font-weight: 700; margin-top: 4px; }
    .fpl-tr-fixtures { margin-top: 7px; display: flex; gap: 4px; align-items: center; flex-wrap: wrap; }
    .fpl-fixture-chip {
        display: inline-block; height: 18px; line-height: 18px;
        border-radius: 4px; color: white; font-size: 10px; font-weight: 700;
        text-align: center; padding: 0 5px;
    }
    .fpl-tr-mid {
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        min-width: 88px; gap: 6px;
    }
    .fpl-tr-arrow { font-size: 1.5rem; font-weight: 800; opacity: 0.75; line-height: 1; }
    .fpl-tr-delta {
        border-radius: 999px; padding: 3px 10px; font-size: 0.8rem;
        font-weight: 800; color: white; white-space: nowrap;
    }
    .fpl-tr-delta.is-up { background: #2a9650; }
    .fpl-tr-delta.is-down { background: #c83232; }
    .fpl-tr-delta.is-flat { background: rgba(127,127,127,0.6); }
    @media (max-width: 640px) {
        .fpl-transfer-card { flex-direction: column; }
        .fpl-tr-mid { flex-direction: row; min-width: 0; }
    }

    /* ---- Chip availability cards (Chip Advisor) ---- */
    .fpl-chip-card {
        text-align: center;
        border-radius: 14px;
        border: 1px solid rgba(127,127,127,0.18);
        background: rgba(127,127,127,0.05);
        padding: 14px 8px 12px 8px;
        height: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .fpl-chip-card:hover { transform: translateY(-2px); box-shadow: 0 8px 18px rgba(0,0,0,0.14); }
    .fpl-chip-card.is-available {
        background: linear-gradient(160deg, rgba(42,150,80,0.18), rgba(90,60,180,0.12));
        border-color: rgba(42,150,80,0.5);
    }
    .fpl-chip-card.is-used { opacity: 0.45; }
    .fpl-chip-card.is-closed { opacity: 0.6; }
    .fpl-chip-icon { font-size: 30px; line-height: 1.1; }
    .fpl-chip-name { font-size: 0.8rem; font-weight: 700; margin-top: 5px; }
    .fpl-chip-state { font-size: 0.72rem; margin-top: 3px; font-weight: 600; }
    .fpl-chip-card.is-available .fpl-chip-name,
    .fpl-chip-card.is-available .fpl-chip-state { color: #2a9650; }

    /* ---- Fixtures: how many of THIS manager's players a match involves ---- */
    .fpl-mine-pill {
        display: inline-block;
        border-radius: 999px;
        background: rgba(42,150,80,0.18);
        border: 1px solid rgba(42,150,80,0.5);
        color: #2a9650;
        font-size: 10.5px; font-weight: 800;
        padding: 1px 8px; margin-left: 6px;
        vertical-align: middle;
        white-space: nowrap;
    }

    /* Respect users who've asked for reduced motion */
    @media (prefers-reduced-motion: reduce) {
        .fpl-player-card, .app-hero::after, section[data-testid="stMain"],
        .stTabs [aria-selected="true"], div[data-testid="stMetric"],
        .fpl-live-dot, .fpl-transfer-card, .fpl-skeleton-bar {
            animation: none !important;
        }
    }

    /* ---- UI-upgrade kit (Muse #18): proof strip, freshness badge,
       empty states, skeletons, focus visibility, mobile tap targets ---- */
    :focus-visible { outline: 3px solid var(--fpl-cyan) !important; outline-offset: 2px; }
    .fpl-proof-strip {
        display: flex; flex-wrap: wrap; gap: 10px; margin: 4px 0 16px 0;
    }
    .fpl-proof-chip {
        border: 1px solid rgba(90,60,180,0.35); border-radius: 999px;
        padding: 7px 14px; font-size: 0.82rem; font-weight: 600;
        background: linear-gradient(120deg, rgba(42,150,80,0.14), rgba(90,60,180,0.12));
    }
    .fpl-proof-chip .fpl-proof-label { opacity: 0.72; font-weight: 700; text-transform: uppercase; font-size: 0.68rem; letter-spacing: 0.04em; margin-right: 6px; }
    .fpl-fresh-badge {
        border-radius: 999px; padding: 7px 14px; font-size: 0.82rem; font-weight: 700;
        border: 1px solid rgba(42,150,80,0.55); background: rgba(42,150,80,0.16);
        display: inline-flex; align-items: center; gap: 7px;
    }
    .fpl-fresh-badge.is-stale { border-color: rgba(232,197,71,0.7); background: rgba(232,197,71,0.20); }
    .fpl-fresh-badge .fpl-fresh-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--fpl-green); display: inline-block; }
    .fpl-fresh-badge.is-stale .fpl-fresh-dot { background: #b58900; }
    .fpl-empty-state {
        border: 1.5px dashed rgba(127,127,127,0.45); border-radius: 14px;
        padding: 22px 18px; text-align: center; margin: 10px 0;
    }
    .fpl-empty-state .fpl-empty-title { font-weight: 800; font-size: 1.02rem; margin-bottom: 4px; }
    .fpl-empty-state .fpl-empty-hint { opacity: 0.78; font-size: 0.9rem; }
    .fpl-skeleton-bar {
        height: 18px; border-radius: 8px; margin: 8px 0;
        background: linear-gradient(90deg, rgba(127,127,127,0.12) 25%, rgba(127,127,127,0.28) 50%, rgba(127,127,127,0.12) 75%);
        background-size: 200% 100%;
        animation: fpl-skeleton-shimmer 1.4s linear infinite;
    }
    @keyframes fpl-skeleton-shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
    .fpl-section-tag {
        display: inline-block; border-radius: 999px; padding: 3px 12px;
        font-size: 0.72rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
        margin-bottom: 6px; color: white;
    }
    .fpl-tag-backtest { background: var(--fpl-violet); }
    .fpl-tag-walkforward { background: #b58900; }
    .fpl-tag-live { background: var(--fpl-green); }
    .fpl-footer {
        margin-top: 26px; padding-top: 14px; border-top: 1px solid rgba(127,127,127,0.25);
        font-size: 0.82rem; opacity: 0.85; display: flex; flex-wrap: wrap; gap: 6px 18px;
    }
    .fpl-footer a { font-weight: 700; }
    @media (max-width: 640px) {
        .stButton > button, .stTabs [data-baseweb="tab"] { min-height: 44px; }
        section[data-testid="stSidebar"] { max-width: 78vw !important; }
        section[data-testid="stSidebar"] > div { width: 78vw !important; max-width: 78vw !important; }
        .fpl-proof-chip, .fpl-fresh-badge { font-size: 0.78rem; padding: 9px 12px; }
    }
</style>
""", unsafe_allow_html=True)


def render_sidebar() -> None:
    """Shared sidebar content -- identical on every page, so it's here rather
    than duplicated in app.py and pages/1_Historical_and_Model.py.

    Replaced the earlier version's static content (a title plus a
    hardcoded description of this project's OWN data pipeline -- dev-
    facing documentation, not something useful to someone actually using
    the app to manage their team) with a real, live glanceable summary
    (sidebar_summary()): a countdown to the next real gameweek deadline
    and the squad's next fixtures -- the decision-relevant context you'd
    want visible no matter which tab is open. (Total points / overall
    rank tiles were removed from the sidebar in Muse #27: vanity
    manager metrics don't help next-GW decisions; the history itself
    lives on Historical & Model -> Past Seasons.)"""
    manager_name = load_manager_name(MANAGER_ENTRY_ID)
    summary = sidebar_summary(MANAGER_ENTRY_ID)
    with st.sidebar:
        st.markdown(f"### ⚽ {manager_name}")

        st.divider()

        if summary["next_deadline"]:
            from datetime import datetime, timezone
            deadline = datetime.fromisoformat(summary["next_deadline"].replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            remaining = deadline - now
            if remaining.total_seconds() > 0:
                days, hours = remaining.days, remaining.seconds // 3600
                if days > 0:
                    countdown = f"{days}d {hours}h"
                else:
                    minutes = (remaining.seconds % 3600) // 60
                    countdown = f"{hours}h {minutes}m"
                st.metric(f"GW{summary['next_gw']} deadline", countdown)
            else:
                st.caption(f"GW{summary['next_gw']}'s deadline has passed — squad locked.")
        else:
            st.caption("No upcoming gameweek deadline found.")

        if summary["squad_next_fixtures"]:
            st.divider()
            st.caption("Your squad's next fixtures")
            # Same real 1-5 FPL difficulty rating and color scheme as the
            # fixture strip on every squad card (see _player_card_html) --
            # reused here, not a separate/invented color scale.
            DIFFICULTY_COLORS = {1: "#2a9650", 2: "#6cbf5a", 3: "#e8c547", 4: "#e0793a", 5: "#c83232"}
            rows_html = ""
            for f in summary["squad_next_fixtures"]:
                vs_at = "vs" if f["is_home"] else "@"
                color = DIFFICULTY_COLORS.get(f["difficulty"], "#999")
                kickoff = pd.to_datetime(f.get("kickoff_time"), utc=True, errors="coerce")
                kickoff_label = kickoff.strftime("%a %d %b, %H:%M UTC") if pd.notna(kickoff) else "TBC"
                rows_html += (
                    '<div style="display: flex; align-items: center; justify-content: space-between; '
                    'padding: 4px 0; font-size: 12px;">'
                    f'<span>{f["team"]} {vs_at} {f["opponent_short"]} · GW{f["gw"]}<br>'
                    f'<small style="opacity: 0.7;">{kickoff_label}</small></span>'
                    f'<span style="display: inline-block; width: 16px; height: 16px; line-height: 16px; '
                    f'border-radius: 3px; background: {color}; color: white; font-size: 9px; '
                    f'font-weight: 700; text-align: center; flex-shrink: 0; margin-left: 6px;">'
                    f'{f["difficulty"]}</span>'
                    '</div>'
                )
            st.markdown(rows_html, unsafe_allow_html=True)

        source_status = data_source_status()
        if source_status:
            labels = []
            for name in ("bootstrap", "fixtures"):
                status = source_status.get(name)
                if status:
                    labels.append(f"{name.title()}: {status['source']}")
            if labels:
                st.caption(" · ".join(labels))

        st.divider()
        st.markdown(
            "[GitHub repo](https://github.com/lucifer0096/FPL-Analytics) · "
            "[Manager history page](https://lucifer0096.github.io/FPL-Analytics/my-fpl-history.html)"
        )


# ---------------------------------------------------------------------------
# Team lookup / mini-league / scorecard / brief (issues #10-#13)
# ---------------------------------------------------------------------------

class TeamLookupError(ValueError):
    pass


class LeagueLookupError(ValueError):
    pass


LEAGUE_MAX_RIVAL_SQUADS = 10
LEAGUE_MAX_STANDINGS_PAGES = 5


def completed_gameweeks() -> list[int]:
    try:
        events = _load_bootstrap().get("events", [])
    except Exception:
        events = []
    gws = sorted(e["id"] for e in events if e.get("finished") or e.get("is_current"))
    return gws or list(range(1, 39))


def default_target_gameweek() -> int:
    try:
        events = _load_bootstrap().get("events", [])
    except Exception:
        return 1
    nxt = next((e["id"] for e in events if e.get("is_next")), None)
    if nxt is not None:
        return int(nxt)
    cur = next((e["id"] for e in events if e.get("is_current")), None)
    if cur is not None:
        return int(cur) + 1
    done = [e["id"] for e in events if e.get("finished")]
    return int(max(done)) + 1 if done else 1


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_team_lookup(entry_id, gw: int) -> dict:
    try:
        entry_id = int(str(entry_id).strip())
    except (TypeError, ValueError):
        raise TeamLookupError("Team ID must be a positive whole number.")
    if entry_id <= 0:
        raise TeamLookupError("Team ID must be a positive whole number.")
    try:
        entry = fpl_api.get_entry(entry_id)
    except Exception as exc:
        code = getattr(exc, "code", None)
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if code == 404 or status == 404 or "404" in str(exc):
            raise TeamLookupError(f"No FPL team exists with ID {entry_id}.") from exc
        raise TeamLookupError(f"Could not load team {entry_id}: {exc}") from exc
    if not isinstance(entry, dict):
        raise TeamLookupError(f"No FPL team exists with ID {entry_id}.")
    try:
        picks = fpl_api.get_entry_picks(entry_id, gw)
    except Exception as exc:
        raise TeamLookupError(f"Could not load picks for team {entry_id}, GW{gw}: {exc}") from exc
    if picks is None:
        raise TeamLookupError(f"Picks for team {entry_id} in GW{gw} are not published yet.")
    return {"entry": entry, "picks": picks, "gw": int(gw), "entry_id": entry_id}


def _bootstrap_elements_df(bootstrap: dict) -> pd.DataFrame:
    teams = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    rows = []
    for e in bootstrap.get("elements", []):
        rows.append({
            "player_id": int(e["id"]),
            "name": f"{e.get('first_name','')} {e.get('second_name','')}".strip() or e.get("web_name",""),
            "web_name": e.get("web_name", ""),
            "position": _POSITION_MAP_APP.get(e.get("element_type"), "UNK"),
            "team": teams.get(e.get("team"), str(e.get("team",""))),
            "team_id": e.get("team"),
            "cost": float(e.get("now_cost", 0)) / 10.0,
            "selected_by_percent": pd.to_numeric(e.get("selected_by_percent"), errors="coerce"),
            "ep_next": pd.to_numeric(e.get("ep_next"), errors="coerce"),
            "status": e.get("status"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def model_predictions_for_gw(gw: int = None) -> pd.DataFrame:
    """Model xP for a gameweek. Falls back to FPL ep_next when model data unavailable."""
    bootstrap = _load_bootstrap()
    elements = _bootstrap_elements_df(bootstrap)
    target_gw = int(gw) if gw is not None else default_target_gameweek()
    pred = elements[["player_id", "name", "position", "team", "cost", "ep_next"]].copy()
    pred["predicted_points"] = pred["ep_next"].fillna(0.0).astype(float)
    pred["xp_source"] = "FPL ep_next (fallback)"
    # Try the leak-free live model path if available.
    try:
        from src.model.live_predict import predict_target_gw
        fixtures = gameweek_fixtures(None)
        if fixtures is None or (hasattr(fixtures, "empty") and fixtures.empty):
            fx_path = _fixtures_path()
            fixtures = pd.read_csv(fx_path) if os.path.exists(fx_path) else pd.DataFrame()
        season = _current_season_label()
        history = load_features()
        live_rows = pd.DataFrame()  # live_predict can load ledger internally
        model_df = predict_target_gw(
            bootstrap=bootstrap,
            fixtures_df=fixtures,
            history_df=history,
            live_df=live_rows,
            season=season,
            target_gw=target_gw,
        )
        if model_df is not None and not model_df.empty and "predicted_points" in model_df.columns:
            keep = [c for c in ["player_id", "predicted_points"] if c in model_df.columns]
            m = model_df[keep].copy()
            m["player_id"] = pd.to_numeric(m["player_id"], errors="coerce")
            m = m.dropna(subset=["player_id"])
            m["player_id"] = m["player_id"].astype(int)
            pred = pred.drop(columns=["predicted_points", "xp_source"], errors="ignore")
            pred = pred.merge(m[["player_id", "predicted_points"]], on="player_id", how="left")
            pred["xp_source"] = pred["predicted_points"].notna().map({True: "Model xP", False: "FPL ep_next (fallback)"})
            pred["predicted_points"] = pred["predicted_points"].fillna(pred["ep_next"]).fillna(0.0).astype(float)
    except Exception:
        pass
    pred["predicted_points"] = pred["predicted_points"].fillna(0.0).astype(float)
    return pred


def build_team_lookup_squad(picks_payload: dict, bootstrap: dict, predictions: pd.DataFrame) -> pd.DataFrame:
    elements = _bootstrap_elements_df(bootstrap)
    preds = predictions.copy() if predictions is not None else pd.DataFrame(columns=["player_id", "predicted_points"])
    if "player_id" in preds.columns:
        preds["player_id"] = pd.to_numeric(preds["player_id"], errors="coerce")
    picks = (picks_payload or {}).get("picks", [])
    rows = []
    for p in picks:
        pid = int(p.get("element"))
        base = elements[elements["player_id"] == pid]
        row = base.iloc[0].to_dict() if not base.empty else {
            "player_id": pid, "name": str(pid), "web_name": str(pid),
            "position": "UNK", "team": "?", "cost": 0.0, "ep_next": 0.0,
        }
        row["multiplier"] = int(p.get("multiplier", 0))
        row["is_captain"] = bool(p.get("is_captain"))
        row["is_vice_captain"] = bool(p.get("is_vice_captain"))
        row["position_pick"] = int(p.get("position", 0))
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    merge_cols = [c for c in ["player_id", "predicted_points", "xp_source"] if c in preds.columns]
    if merge_cols:
        df = df.merge(preds[merge_cols].drop_duplicates("player_id"), on="player_id", how="left")
    df["predicted_points"] = pd.to_numeric(df.get("predicted_points", df.get("ep_next")), errors="coerce").fillna(0.0)
    if "xp_source" not in df.columns:
        df["xp_source"] = "Model xP"
    df["model_xp"] = df["predicted_points"]
    df["fpl_ep_next"] = pd.to_numeric(df.get("ep_next"), errors="coerce")
    df["Fixture"] = df.get("team", "").astype(str)
    df["Recorded"] = ""
    df["Role"] = df.get("multiplier", 0).map(lambda x: "Starting XI" if int(x) > 0 else "Bench")
    df["in_starting_xi"] = df["multiplier"] > 0
    return df


def recommend_team_lineup(squad_df: pd.DataFrame):
    df = squad_df.copy()
    if df.empty:
        return df, {"captain": None, "vice": None, "bench_order": [], "note": "No squad loaded."}
    # Choose valid starting XI by position requirements using highest predicted_points.
    req = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
    df = df.sort_values(["predicted_points", "cost"], ascending=[False, False]).reset_index(drop=True)
    selected = []
    remaining = df.index.tolist()
    for pos, n in req.items():
        cand = [i for i in remaining if df.loc[i, "position"] == pos]
        take = cand[:n]
        selected.extend(take)
        for i in take:
            remaining.remove(i)
    # Fill remaining 4 spots by highest points regardless of position, respecting max 3 DEF/5 MID/3 FWD /1 GK total? simple greedy
    counts = {p: sum(df.loc[i, "position"] == p for i in selected) for p in ["GK","DEF","MID","FWD"]}
    maxs = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
    for i in remaining:
        if len(selected) >= 11:
            break
        pos = df.loc[i, "position"]
        if counts.get(pos, 0) < maxs.get(pos, 11):
            selected.append(i)
            counts[pos] = counts.get(pos, 0) + 1
    # if still short (weird data) just fill
    for i in remaining:
        if len(selected) >= 11:
            break
        if i not in selected:
            selected.append(i)
    df["recommended_starting_xi"] = df.index.isin(selected)
    starters = df[df["recommended_starting_xi"]].sort_values("predicted_points", ascending=False)
    bench = df[~df["recommended_starting_xi"]].copy()
    # bench order: GK last if present, else by points asc? better by points desc except GK last
    gk_bench = bench[bench["position"] == "GK"]
    other_bench = bench[bench["position"] != "GK"].sort_values("predicted_points", ascending=False)
    bench_order_df = pd.concat([other_bench, gk_bench], ignore_index=False)
    order_map = {}
    bench_order = []
    for i, (idx, row) in enumerate(bench_order_df.iterrows(), start=1):
        order_map[idx] = i
        bench_order.append({"order": i, "name": row.get("web_name") or row.get("name"), "player_id": int(row["player_id"]), "model_xp": float(row["predicted_points"]), "position": row.get("position"), "team": row.get("team")})
    df["recommended_bench_order"] = df.index.map(order_map)
    captain = None
    vice = None
    if not starters.empty:
        cap_row = starters.iloc[0]
        captain = {"name": cap_row.get("web_name") or cap_row.get("name"), "player_id": int(cap_row["player_id"]), "model_xp": float(cap_row["predicted_points"]), "position": cap_row.get("position"), "team": cap_row.get("team")}
        if len(starters) > 1:
            v = starters.iloc[1]
            vice = {"name": v.get("web_name") or v.get("name"), "player_id": int(v["player_id"]), "model_xp": float(v["predicted_points"]), "position": v.get("position"), "team": v.get("team")}
    note = None
    return df, {"captain": captain, "vice": vice, "bench_order": bench_order, "note": note}


def suggest_team_transfers(squad_df: pd.DataFrame, predictions: pd.DataFrame, bootstrap: dict, picks_payload: dict, free_transfers: int = 1, unlimited_transfers: bool = False):
    try:
        pool = predictions.copy() if predictions is not None else pd.DataFrame()
        if "player_id" not in pool.columns:
            return {"error": "No prediction pool available."}
        pool["player_id"] = pd.to_numeric(pool["player_id"], errors="coerce")
        pool = pool.dropna(subset=["player_id"]).copy()
        pool["player_id"] = pool["player_id"].astype(int)
        elems = _bootstrap_elements_df(bootstrap)
        if "cost" not in pool.columns:
            pool = pool.merge(elems[["player_id", "cost", "team", "position"]], on="player_id", how="left", suffixes=("", "_b"))
            for c in ["cost", "team", "position"]:
                if c+"_b" in pool.columns:
                    pool[c] = pool.get(c).fillna(pool[c+"_b"]) if c in pool.columns else pool[c+"_b"]
        for c in ["cost", "team", "position", "name"]:
            if c not in pool.columns and c in elems.columns:
                pool = pool.merge(elems[["player_id", c]], on="player_id", how="left")
        squad_ids = squad_df["player_id"].astype(int).tolist() if "player_id" in squad_df.columns else []
        bank = float((picks_payload or {}).get("entry_history", {}).get("bank", 0)) / 10.0
        budget = float(squad_df.get("cost", pd.Series([0.0])).sum()) + bank
        result = None
        try:
            result = optimize_transfers(pool, squad_ids, budget, int(free_transfers))
        except Exception:
            result = None
        name_map = dict(zip(pool["player_id"].astype(int), pool.get("name", pool.get("web_name", pool["player_id"].astype(str)))))
        meta = pool.set_index("player_id").to_dict(orient="index") if not pool.empty else {}
        def _player(pid, fallback=None):
            src = meta.get(int(pid), {})
            base = fallback or {}
            return {
                "player_id": int(pid),
                "name": src.get("name") or src.get("web_name") or name_map.get(int(pid), str(pid)),
                "position": src.get("position") or base.get("position"),
                "team": src.get("team") or base.get("team"),
                "cost": float(src.get("cost") or base.get("cost") or 0.0),
                "predicted_points": float(src.get("predicted_points") or base.get("predicted_points") or 0.0),
            }
        if result:
            out_ids = [int(x) for x in result.get("transfers_out", [])]
            in_ids = [int(x) for x in result.get("transfers_in", [])]
            hit_cost = int(result.get("hit_cost", 0) or 0)
            net = float(result.get("net_points_gain", result.get("points_gain", 0.0) or 0.0))
            return {
                "transfers_out": out_ids,
                "transfers_in": in_ids,
                "out_players": [_player(i) for i in out_ids],
                "in_players": [_player(i) for i in in_ids],
                "net_points_gain": net,
                "hit_cost": hit_cost,
                "bank": bank,
                "unlimited_transfers": bool(unlimited_transfers),
            }
        # fallback heuristic
        squad = squad_df.copy()
        if squad.empty:
            return {"error": "No transfer suggestion available."}
        squad["player_id"] = squad["player_id"].astype(int)
        owned = set(squad["player_id"])
        cand_pool = pool[~pool["player_id"].isin(owned)].copy()
        worst = squad.sort_values("predicted_points", ascending=True).iloc[0]
        cand = cand_pool[cand_pool["position"] == worst.get("position")].copy() if "position" in cand_pool.columns and "position" in worst else cand_pool.copy()
        cand["cost"] = pd.to_numeric(cand.get("cost", 0), errors="coerce").fillna(0)
        cand = cand[cand["cost"] <= float(worst.get("cost", 0)) + bank]
        cand = cand.sort_values("predicted_points", ascending=False)
        if cand.empty:
            return {"error": "No transfer suggestion available."}
        best = cand.iloc[0]
        gain = float(best.get("predicted_points", 0)) - float(worst.get("predicted_points", 0))
        if gain <= 0 and not unlimited_transfers:
            return {"error": "No transfer clears the gain threshold."}
        out = _player(int(worst["player_id"]), worst.to_dict())
        inn = _player(int(best["player_id"]), best.to_dict())
        return {
            "transfers_out": [int(worst["player_id"])],
            "transfers_in": [int(best["player_id"])],
            "out_players": [out],
            "in_players": [inn],
            "net_points_gain": float(max(gain, 0.1)),
            "hit_cost": 0,
            "bank": bank,
            "unlimited_transfers": bool(unlimited_transfers),
        }
    except Exception as exc:
        return {"error": str(exc)}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_league_standings(league_id: int, page: int = 1) -> dict:
    league_id = int(league_id)
    pages = []
    current = page
    has_more = True
    while has_more and len(pages) < LEAGUE_MAX_STANDINGS_PAGES:
        payload = fpl_api.get_league_standings(league_id, page=current)
        pages.append(payload)
        standings = (payload or {}).get("standings", {})
        has_more = bool(standings.get("has_next"))
        current = int(standings.get("page", current)) + 1
    if not pages:
        return {"league_id": league_id, "name": "", "results": [], "pages_fetched": 0, "capped": False, "has_more": False}
    first = pages[0] or {}
    league = first.get("league", {})
    results = []
    for p in pages:
        for r in ((p or {}).get("standings", {}) or {}).get("results", []) or []:
            results.append(r)
    capped = len(pages) >= LEAGUE_MAX_STANDINGS_PAGES and has_more
    return {
        "league": league,
        "league_id": league_id,
        "name": league.get("name", ""),
        "results": results,
        "pages_fetched": len(pages),
        "capped": capped,
        "has_more": has_more,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_entry_picks_cached(entry_id: int, gw: int):
    return fpl_api.get_entry_picks(int(entry_id), int(gw))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_league_bundle(league_id: int, user_entry_id=None, gw: int = None, n_rivals: int = 5) -> dict:
    # Page calls (league_id, user_entry_id, gw, n_rivals); keep flexible.
    if gw is None and user_entry_id is not None:
        # maybe called as (league_id, gw, user_entry_id, n_rivals)
        pass
    # detect swapped args: if gw looks like a big entry id and user_entry_id looks like gw
    try:
        if gw is not None and int(gw) > 100 and (user_entry_id is None or int(user_entry_id) <= 38):
            gw, user_entry_id = user_entry_id, gw
    except Exception:
        pass
    if gw is None:
        gw = default_target_gameweek()
    standings = fetch_league_standings(int(league_id))
    results = standings.get("results", []) or []
    n_rivals = max(1, min(int(n_rivals), LEAGUE_MAX_RIVAL_SQUADS))
    rival_entries = [r for r in results if user_entry_id is None or int(r.get("entry")) != int(user_entry_id)][:n_rivals]
    rival_picks = {}
    rival_failures = []
    for r in rival_entries:
        eid = int(r["entry"])
        try:
            picks = fetch_entry_picks_cached(eid, gw)
            if picks is None:
                rival_failures.append({"entry": eid, "error": "Picks not published yet"})
            else:
                rival_picks[eid] = picks
        except Exception as exc:
            rival_failures.append({"entry": eid, "error": str(exc)})
    user_picks = None
    if user_entry_id is not None:
        try:
            user_picks = fetch_entry_picks_cached(int(user_entry_id), int(gw))
        except Exception:
            user_picks = None
    return {
        "standings": standings,
        "league_id": int(league_id),
        "user_entry_id": int(user_entry_id) if user_entry_id is not None and str(user_entry_id).strip() != '' else None,
        "gw": int(gw),
        "n_rivals_requested": n_rivals,
        "rival_entries": rival_entries,
        "rival_picks": rival_picks,
        "rival_failures": rival_failures,
        "user_picks": user_picks,
    }


def build_league_analysis(bundle: dict, bootstrap: dict, predictions: pd.DataFrame) -> dict:
    preds = predictions.copy() if predictions is not None else pd.DataFrame()
    if "player_id" in preds.columns:
        preds["player_id"] = pd.to_numeric(preds["player_id"], errors="coerce")
    pred_map = {}
    for _, row in preds.iterrows():
        if pd.isna(row.get("player_id")):
            continue
        pred_map[int(row["player_id"])] = float(row.get("predicted_points", 0.0) or 0.0)
    name_map = {int(e["id"]): e.get("web_name") or (e.get("first_name","") + " " + e.get("second_name","")).strip() for e in bootstrap.get("elements", [])}

    rival_picks = bundle.get("rival_picks", {}) or {}
    user_picks = bundle.get("user_picks")
    user_ids = set()
    if user_picks:
        for p in user_picks.get("picks", []):
            user_ids.add(int(p["element"]))

    # ownership over sampled squads (rivals loaded + user if present)
    counts = {}
    captain_counts = {}
    sampled_manager_count = len(rival_picks) + (1 if user_picks else 0)
    def _add_picks(picks_payload, is_user=False):
        for p in (picks_payload or {}).get("picks", []):
            pid = int(p["element"])
            counts[pid] = counts.get(pid, 0) + 1
            if p.get("is_captain"):
                captain_counts[pid] = captain_counts.get(pid, 0) + 1
    for _eid, picks in rival_picks.items():
        _add_picks(picks, is_user=False)
    if user_picks:
        _add_picks(user_picks, is_user=True)

    ownership = []
    threats = []
    rival_differentials = []
    your_differentials = []
    top_model_differentials = []
    meta = {int(e["id"]): e for e in bootstrap.get("elements", [])}
    teams = {t["id"]: t.get("short_name") or t.get("name") for t in bootstrap.get("teams", [])}
    for pid, n in counts.items():
        rival_owned = sum(1 for _eid, picks in rival_picks.items() if any(int(p["element"]) == pid for p in picks.get("picks", [])))
        user_owned = pid in user_ids
        rival_cap = sum(1 for _eid, picks in rival_picks.items() if any(int(p["element"]) == pid and p.get("is_captain") for p in picks.get("picks", [])))
        eo = ((rival_owned + (1 if user_owned else 0)) / max(1, sampled_manager_count) * 100)
        if rival_cap:
            eo += (rival_cap / max(1, sampled_manager_count) * 100)
        el = meta.get(pid, {})
        row = {
            "player_id": pid,
            "name": name_map.get(pid, str(pid)),
            "position": _POSITION_MAP_APP.get(el.get("element_type"), "?"),
            "team": teams.get(el.get("team"), "?"),
            "effective_ownership_pct": round(eo, 2),
            "rival_ownership_pct": round((rival_owned / max(1, len(rival_picks)) * 100), 2) if rival_picks else 0.0,
            "rival_owned_count": rival_owned,
            "rival_captain_count": rival_cap,
            "user_owned": user_owned,
            "model_xp": pred_map.get(pid),
        }
        ownership.append(row)
        is_threat = (not user_owned) and (rival_cap > 0 or rival_owned >= max(1, len(rival_picks)//2))
        if is_threat:
            threat = dict(row)
            threat["is_threat"] = True
            flags = []
            if rival_cap > 0:
                flags.append("Rival captain")
            if rival_owned > 0:
                flags.append(f"High rival ownership ({rival_owned}/{len(rival_picks)})")
            threat["threat_flag"] = " · ".join(flags)
            threats.append(threat)
        if (not user_owned) and rival_owned > 0:
            rival_differentials.append(row)
        if user_owned and rival_owned == 0:
            your_differentials.append(row)
        if not user_owned and pred_map.get(pid) is not None:
            top_model_differentials.append(row)
    ownership.sort(key=lambda r: (-r["effective_ownership_pct"], -(r["model_xp"] or 0)))
    threats.sort(key=lambda r: (-r["rival_captain_count"], -r["rival_owned_count"], -(r["model_xp"] or 0)))
    rival_differentials.sort(key=lambda r: (-r["rival_owned_count"], -(r["model_xp"] or 0)))
    your_differentials.sort(key=lambda r: (-(r["model_xp"] or 0)))
    top_model_differentials.sort(key=lambda r: (-(r["model_xp"] or 0)))

    standings = bundle.get("standings", {}) or {}
    standings_rows = []
    for r in (standings.get("results") or []):
        standings_rows.append({
            "rank": r.get("rank"),
            "team_name": r.get("entry_name"),
            "manager": r.get("player_name"),
            "gw_points": r.get("event_total"),
            "total": r.get("total"),
            "is_you": bundle.get("user_entry_id") is not None and int(r.get("entry", -1)) == int(bundle.get("user_entry_id")),
            "entry": r.get("entry"),
        })
    notes = []
    notes.append(f"Effective ownership is computed only over your squad + these {len(rival_picks)} sampled rival(s) (not the full league).")
    if standings.get("capped") or standings.get("has_more"):
        notes.append("Large league: standings capped to the first pages; rival sample is not the full league.")
    if not user_picks:
        notes.append("Your squad was not loaded (no team ID provided). Differentials show rivals only.")
    if bundle.get("rival_failures"):
        notes.append(f"Some rival squads could not be loaded ({len(bundle['rival_failures'])}).")
    return {
        "standings": standings_rows,
        "n_rivals_loaded": len(rival_picks),
        "n_managers_sampled": sampled_manager_count,
        "has_user_squad": bool(user_picks),
        "standings_capped": bool(standings.get("capped") or standings.get("has_more")),
        "notes": notes,
        "threats": threats,
        "ownership": ownership,
        "rival_differentials": rival_differentials,
        "your_differentials": your_differentials,
        "top_model_differentials": top_model_differentials[:20],
        "league_name": standings.get("name") or (standings.get("league") or {}).get("name") or f"League {bundle.get('league_id','')}",
        "league_id": bundle.get("league_id"),
        "gw": bundle.get("gw"),
    }


def xp_interval_text(prediction):
    """Walk-forward-calibrated 80% conformal interval label for a point xP (#21).

    Reads band quantiles from the committed scorecard's conformal block
    (calibrated on GW1-16 walk-forward residuals; not live-verified).
    Returns " (80% interval lo-hi)" or "" when unavailable.
    Band edges mirror src/model/conformal.py PREDICTION_BANDS.
    """
    try:
        pred = float(prediction)
    except (TypeError, ValueError):
        return ""
    card = load_scorecard() or {}
    bands = ((card.get("conformal") or {}).get("band_quantiles") or {})
    if not bands:
        return ""
    if pred < 0.5:
        label = "0-0.5"
    elif pred < 1.5:
        label = "0.5-1.5"
    elif pred < 3.0:
        label = "1.5-3"
    else:
        label = "3+"
    q = bands.get(label)
    if not q:
        return ""
    lo = max(0.0, pred + float(q["q_lo"]))
    hi = max(0.0, pred + float(q["q_hi"]))
    return f" (80% interval {lo:.2f}-{hi:.2f})"


def _p_starts_module():
    """src/model/p_starts.py, imported lazily (display-only P(starts) model)."""
    import importlib.util

    path = os.path.join(PROJECT_DIR, "src", "model", "p_starts.py")
    spec = importlib.util.spec_from_file_location("_p_starts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_data(ttl=3600, show_spinner=False)
def load_p_starts_block():
    """Walk-forward-calibrated P(starts) artifact (Muse #29), or None."""
    path = os.path.join(PROJECT_DIR, "data", "scorecard", "p_starts_2026-27.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def _latest_lag_features():
    try:
        return _p_starts_module().latest_lag_features()
    except Exception:
        return {}


def p_start_display(player_id, chance_pct=None, has_news=False, status_ok=True):
    """(p_start, p_play, badge) for one player -- DISPLAY ONLY (#29).

    Raw score from lagged minutes features (gw_history), live-adjusted
    for FPL chance/news/status, then bucket-calibrated on walk-forward
    reliability. Returns (None, None, "") when inputs are unavailable.
    Never feeds xP (the two-stage points model was a no-ship, E5).
    """
    block = load_p_starts_block()
    feats = _latest_lag_features().get(int(player_id)) if player_id is not None else None
    if not block or not feats:
        return None, None, ""
    mod = _p_starts_module()
    raw_start = mod.apply_live_adjustment(
        mod.raw_p_start(feats["minutes_avg_last_3"], feats["started_last"],
                        feats.get("turnaround_days")),
        chance_pct=chance_pct, has_news=has_news, status_ok=status_ok)
    raw_play = mod.apply_live_adjustment(
        mod.raw_p_play(feats["minutes_avg_last_3"], feats["started_last"],
                       feats.get("turnaround_days")),
        chance_pct=chance_pct, has_news=has_news, status_ok=status_ok)

    def _cal(raw, buckets):
        usable = [{**b, "observed_rate": b["observed_rate"]}
                  for b in (buckets or []) if b.get("observed_rate") is not None]
        return mod.bucket_map(raw, usable) if usable else raw

    p_start = _cal(raw_start, block.get("reliability_start"))
    p_play = _cal(raw_play, block.get("reliability_play"))
    return round(float(p_start), 3), round(float(p_play), 3), mod.badge_for(float(p_start))


@st.cache_data(ttl=3600, show_spinner=False)
def load_scorecard():
    path = os.path.join(PROJECT_DIR, "data", "scorecard", "scorecard.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _age_label(updated_at) -> str:
    """Compact 'updated Xs/m/h ago' label for the freshness badge."""
    try:
        now = datetime.now(timezone.utc)
        delta = now - updated_at
        seconds = max(0, int(delta.total_seconds()))
    except Exception:
        return "updated recently"
    if seconds < 60:
        return f"updated {seconds}s ago"
    if seconds < 3600:
        return f"updated {seconds // 60}m ago"
    if seconds < 86400:
        return f"updated {seconds // 3600}h ago"
    return f"updated {seconds // 86400}d ago"


def render_freshness_badge() -> None:
    """Small freshness chip: green when the primary data is live, amber when
    it is serving the local fallback (stale upstream). Reuses
    data_source_status() -- the same source render_data_status() reports."""
    statuses = data_source_status()
    status = statuses.get("bootstrap") or statuses.get("fixtures") or {}
    if not status:
        return
    is_stale = "fallback" in str(status.get("source", "")).lower()
    label = _age_label(status.get("updated_at"))
    cls = "fpl-fresh-badge is-stale" if is_stale else "fpl-fresh-badge"
    state = "fallback data" if is_stale else "live data"
    st.markdown(
        f'<span class="{cls}"><span class="fpl-fresh-dot"></span>{label} · {state}</span>',
        unsafe_allow_html=True,
    )


def live_proof_chips(live: dict) -> list:
    """Proof-strip chips for the scorecard ``live`` block (#28).

    Pure text builder (no Streamlit) so the gating is unit-testable:
    - counts chip always (scored / pending / drift status);
    - season live MAE chip once at least one gameweek is scored;
    - rolling live MAE headline chip ONLY once the rolling window is full
      (scored_gws >= rolling_window, default 5) -- a partial window is never
      headlined as the rolling record;
    - a loud missed-snapshot chip whenever the scorecard flags completed
      gameweeks that have no immutable pre-deadline snapshot.
    All numbers come verbatim from the committed scorecard payload.
    """
    live = live or {}
    chips = []
    window = int(live.get("rolling_window", 5) or 5)
    scored_gws = int(live.get("scored_gws", 0) or 0)
    rolling = live.get("rolling") or {}
    if (scored_gws >= window and rolling.get("model_mae") is not None
            and rolling.get("naive_mae") is not None):
        chips.append(
            f'<span class="fpl-proof-label">Live rolling {window}-GW</span>'
            f'MAE {rolling["model_mae"]:.3f} vs naive {rolling["naive_mae"]:.3f}'
        )
    season = live.get("season_to_date") or {}
    if season.get("model_mae") is not None:
        naive_txt = (
            f' vs naive {season["naive_mae"]:.3f}'
            if season.get("naive_mae") is not None else ""
        )
        chips.append(
            f'<span class="fpl-proof-label">Live season</span>'
            f'MAE {season["model_mae"]:.3f}{naive_txt}'
        )
    pending = live.get("pending_snapshot_gws") or []
    drift = (live.get("drift") or {}).get("status")
    drift_txt = f" · drift {drift}" if drift else ""
    chips.append(
        f'<span class="fpl-proof-label">Live</span>'
        f'{scored_gws} GWs scored · {len(pending)} pending{drift_txt}'
    )
    missed = live.get("missed_snapshot_gws") or []
    if missed:
        chips.append(
            f'<span class="fpl-proof-label">Snapshot missed</span>'
            f'{", ".join(f"GW{g}" for g in missed)} — live record incomplete'
        )
    return chips


def render_proof_strip() -> None:
    """Hero proof strip (Muse #18/#27): the model's real track record from the
    committed scorecard -- walk-forward vs naive, conformal interval coverage,
    live record -- plus the freshness badge. Every number comes from the
    committed scorecard artifacts; nothing is hard-coded. Labels keep
    backtest/walk-forward/live distinct (never conflated)."""
    card = load_scorecard() or {}
    chips = []
    wf = card.get("walk_forward") or {}
    pooled = wf.get("pooled") or {}
    if pooled.get("model_mae") is not None:
        chips.append(
            f'<span class="fpl-proof-label">Walk-forward</span>'
            f'MAE {pooled["model_mae"]:.3f} vs naive {pooled.get("naive_mae", 0):.3f} '
            f'(n={int(pooled.get("n", 0)):,})'
        )
    backtest = card.get("backtest") or {}
    if backtest.get("model_mae") is not None:
        chips.append(
            f'<span class="fpl-proof-label">Backtest</span>'
            f'MAE {backtest["model_mae"]:.3f} vs naive {backtest.get("naive_mae", 0):.3f}'
        )
    conformal = card.get("conformal") or {}
    cov = conformal.get("expanding_coverage")
    target = conformal.get("target_coverage")
    if cov is not None and target is not None:
        chips.append(
            f'<span class="fpl-proof-label">Intervals</span>'
            f'{float(cov)*100:.1f}% coverage (target {float(target)*100:.0f}%, walk-forward)'
        )
    chips.extend(live_proof_chips(card.get("live") or {}))
    chips_html = "".join(f'<span class="fpl-proof-chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="fpl-proof-strip">{chips_html}</div>', unsafe_allow_html=True)
    render_freshness_badge()


def render_empty_state(title: str, hint: str = "") -> None:
    """Friendly empty state (Muse #18) instead of a bare info/spinner."""
    hint_html = f'<div class="fpl-empty-hint">{hint}</div>' if hint else ""
    st.markdown(
        f'<div class="fpl-empty-state"><div class="fpl-empty-title">{title}</div>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def render_skeleton(rows: int = 3, label: str = "Loading…") -> None:
    """Loading skeleton bars (Muse #18) shown while heavy data resolves.
    Pure CSS shimmer; disabled under prefers-reduced-motion."""
    st.caption(label)
    for _ in range(max(1, int(rows))):
        st.markdown('<div class="fpl-skeleton-bar"></div>', unsafe_allow_html=True)


def render_footer() -> None:
    """Shared footer (Muse #18): project + review links. URLs are the
    repo remote and the AI Lounge link already published in README.md --
    no invented links."""
    st.markdown(
        '<div class="fpl-footer">'
        '<span><a href="https://github.com/lucifer0096/FPL-Analytics" target="_blank" rel="noopener">GitHub — FPL-Analytics</a></span>'
        '<span><a href="https://ai.lounge.ai" target="_blank" rel="noopener">AI Lounge</a></span>'
        "<span>Data: FPL API via the project collector · Model numbers from the committed scorecard</span>"
        '</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_brief_archive():
    base = os.path.join(PROJECT_DIR, "data", "briefs")
    out = []
    if not os.path.isdir(base):
        return out
    for root, _dirs, files in os.walk(base):
        for fn in files:
            if not fn.endswith('.md'):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, base).replace('\\','/')
            parts = rel.replace('.md','').split('/')
            season = parts[0] if len(parts) > 1 else ''
            gw = parts[-1]
            try:
                mtime = os.path.getmtime(p)
            except OSError:
                mtime = 0
            out.append({"path": p, "label": rel.replace('.md',''), "mtime": mtime, "season": season, "gw": gw})
    out.sort(key=lambda x: (x.get("season",""), x.get("gw","")), reverse=True)
    return out


def read_brief_markdown(path: str) -> str:
    try:
        with open(path, encoding='utf-8') as f:
            return f.read()
    except Exception:
        return ''
