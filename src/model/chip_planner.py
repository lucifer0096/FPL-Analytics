"""Chip planner: expected points gain per upcoming gameweek (Muse issue #30).

Answers: for each upcoming gameweek, what is the expected points gain of
upgrading the manager's current squad to the best FPL-rules squad for that
gameweek, and which upcoming gameweek has the best expected gain?

Honest labelling (display/analysis only, never feeds xP):

- The FIRST upcoming gameweek uses FPL's real ``ep_next`` per available
  player (the real signal FPL itself publishes).
- Later gameweeks use the trained single-stage xP model, scored leak-free
  on stub rows (target-gameweek outcomes are never read; same mechanism as
  the pre-deadline snapshot path in ``pre_deadline.py``). Each later row is
  labelled ``model``.
- The best squad per GW is the FPL-rules optimum (15-man, exactly
  2 GK / 5 DEF / 5 MID / 3 FWD, total cost <= 100, at most 3 per club),
  solved with ``optimizer.optimize_squad`` on that GW's projected pool.
- The current squad's total for a GW is the sum of the manager's squad
  players' projected points for that GW (players not in that GW's pool
  contribute 0).
- A chip used now takes effect for the next GW only; the best window is
  actionable if it is the first upcoming GW, otherwise the chip must be
  used at the transfer window before that GW (chips reset once per half).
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
from optimizer import optimize_squad  # noqa: E402
from predict import load_model  # noqa: E402

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

ASSUMPTIONS = [
    "The first upcoming GW uses FPL's real `ep_next` (real signal, no model uncertainty).",
    "Later GWs use the trained xP model scored on leak-free stub rows (target-GW outcomes are never read); each is labelled 'model'.",
    "The best squad per GW is the FPL-rules optimum (15-man, 2 GK/5 DEF/5 MID/3 FWD, budget 100, max 3 per club).",
    "Your squad's total for a GW is the sum of your squad players' projected points for that GW (players not in that GW's pool contribute 0).",
    "A chip used now takes effect for the next GW only; the best window is actionable if it is the first upcoming GW, otherwise the chip must be used at the transfer window before that GW (chips reset once per half).",
]


def default_base_dir() -> str:
    return os.path.abspath(os.path.join(_HERE, "..", ".."))


def _season_from_bootstrap(bootstrap: dict) -> str:
    for event in bootstrap.get("events", []):
        year = str(event.get("deadline_time", ""))[:4]
        if year.isdigit():
            y = int(year)
            return f"{y}-{str(y + 1)[2:]}"
    return "2026-27"


def load_base(base_dir: str | None = None) -> dict:
    """Load the committed bootstrap plus the best available fixtures source.

    Prefers ``data/raw/<season>/fixtures.csv`` (collector output) and falls
    back to the tracked ``data/dashboard_fixtures.csv`` dump."""
    base = base_dir or default_base_dir()
    path = os.path.join(base, "data", "dashboard_bootstrap.json")
    with open(path, encoding="utf-8") as f:
        bootstrap = json.load(f)
    season = _season_from_bootstrap(bootstrap)
    fixtures = None
    raw_path = os.path.join(base, "data", "raw", season, "fixtures.csv")
    if os.path.exists(raw_path):
        fixtures = pd.read_csv(raw_path)
    else:
        fb_path = os.path.join(base, "data", "dashboard_fixtures.csv")
        if os.path.exists(fb_path):
            fixtures = pd.read_csv(fb_path)
    return {"base_dir": base, "bootstrap": bootstrap, "season": season, "fixtures": fixtures}


def upcoming_gw_list(bootstrap: dict, limit: int = 3) -> list[int]:
    """Ids of not-finished events, ascending, capped at ``limit``."""
    gws = [int(e["id"]) for e in bootstrap.get("events", []) if not e.get("finished")]
    return gws[:limit]


def kickoff_by_gw(fixtures: pd.DataFrame | None) -> dict[int, str]:
    """Map gameweek id -> earliest kickoff time (string) for known fixtures."""
    out: dict[int, str] = {}
    if fixtures is None or fixtures.empty:
        return out
    df = fixtures[["event", "kickoff_time"]].copy()
    df["event"] = pd.to_numeric(df["event"], errors="coerce")
    df = df.dropna(subset=["event"])
    df["event"] = df["event"].astype(int)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True, errors="coerce")
    for gw, kt in df.groupby("event")["kickoff_time"].min().items():
        out[int(gw)] = kt.strftime("%Y-%m-%d %H:%M UTC") if pd.notna(kt) else None
    return out


def real_pool(bootstrap: dict) -> pd.DataFrame:
    """Pool for the first upcoming GW: available players with real ep_next."""
    team_by_id = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    rows = []
    for p in bootstrap.get("elements", []):
        if p.get("status") != "a":
            continue
        rows.append({
            "player_id": int(p["id"]),
            "position": POSITION_MAP.get(p.get("element_type")),
            "team": team_by_id.get(p.get("team")),
            "cost": float(p.get("now_cost") or 0) / 10.0,
            "predicted_points": float(p.get("ep_next") or 0),
        })
    return pd.DataFrame(rows, columns=["player_id", "position", "team", "cost", "predicted_points"])


def model_pool(ctx: dict, gw: int, ledger: pd.DataFrame, model, bootstrap: dict) -> tuple[pd.DataFrame, dict | None]:
    """Projected pool for a non-first upcoming GW via the leak-free live
    prediction path. Returns (pool, agreement) where agreement describes
    the model's mean difference vs the naive baseline (None when not
    computable)."""
    fixtures = ctx["fixtures"]
    pred = live_predict.predict_upcoming_gameweek(
        bootstrap, fixtures, ledger, pd.DataFrame(), ctx["season"], gw, model)
    if pred is None or pred.empty:
        return pd.DataFrame(columns=["player_id", "position", "team", "cost", "predicted_points"]), None
    status_by_id = {p["id"]: p.get("status") for p in bootstrap.get("elements", [])}
    mask = pred["player_id"].apply(lambda x: status_by_id.get(int(x)) == "a")
    sub = pred[mask]
    if sub.empty:
        return pd.DataFrame(columns=["player_id", "position", "team", "cost", "predicted_points"]), None
    pool = pd.DataFrame({
        "player_id": sub["player_id"].astype(int).values,
        "position": sub["position"].values,
        "team": sub["team"].values,
        "cost": pd.to_numeric(sub["cost"], errors="coerce").fillna(0.0).values,
        "predicted_points": pd.to_numeric(sub["predicted_points"], errors="coerce").fillna(0.0).values,
    })
    diff = pd.to_numeric(sub["predicted_points"], errors="coerce") - pd.to_numeric(sub["naive_baseline"], errors="coerce")
    diff = diff.dropna()
    agreement = None
    if not diff.empty:
        agreement = {
            "n": int(len(diff)),
            "mean_model_minus_naive": round(float(diff.mean()), 4),
        }
    return pool, agreement


def best_squad_total(pool_df: pd.DataFrame | None) -> float | None:
    """Total predicted points of the optimal 15-man squad for a GW pool."""
    if pool_df is None or pool_df.empty:
        return None
    try:
        squad = optimize_squad(pool_df)
        return float(pd.to_numeric(squad["predicted_points"], errors="coerce").fillna(0.0).sum())
    except Exception:
        return None


def squad_player_ids(squad_df) -> set[int]:
    """Player ids from a squad-like DataFrame (or empty set)."""
    if squad_df is None or not isinstance(squad_df, pd.DataFrame) or "player_id" not in squad_df.columns:
        return set()
    ids = set()
    for x in squad_df["player_id"].tolist():
        try:
            if x is not None and pd.notna(x):
                ids.add(int(x))
        except (TypeError, ValueError):
            continue
    return ids


def current_total(player_ids: set[int], pool_df: pd.DataFrame | None) -> float:
    """Sum of the given squad players' projected points in a GW pool."""
    if pool_df is None or pool_df.empty or not player_ids:
        return 0.0
    sub = pool_df[pool_df["player_id"].isin(set(player_ids))]
    return float(pd.to_numeric(sub["predicted_points"], errors="coerce").fillna(0.0).sum())


def build_chip_plan(squad_df, base_dir: str | None = None, max_gws: int = 3) -> dict:
    """Build the per-upcoming-GW expected gain table plus the recommendation.

    ``squad_df`` is the manager's current squad (any DataFrame with a
    ``player_id`` column, e.g. the built squad)."""
    plan = {
        "base_dir": base_dir or default_base_dir(),
        "gws": [],
        "rows": [],
        "recommendation": None,
        "assumptions": list(ASSUMPTIONS),
        "note": None,
    }
    try:
        ctx = load_base(plan["base_dir"])
    except Exception as ex:
        plan["note"] = f"Base data unavailable ({ex})."
        return plan
    bootstrap = ctx["bootstrap"]
    gws = upcoming_gw_list(bootstrap, max_gws)
    plan["gws"] = gws
    if not gws:
        plan["note"] = "No upcoming gameweeks found in the bootstrap."
        return plan
    if squad_df is None:
        plan["note"] = "A current squad (player ids) is required to compute per-GW gains."
        return plan
    ids = squad_player_ids(squad_df)
    kickoff = kickoff_by_gw(ctx["fixtures"])
    first = gws[0]
    ledger = None
    model = None
    for gw in gws:
        if gw == first:
            pool = real_pool(bootstrap)
            source = "real"
            agreement = None
        else:
            if ledger is None:
                ledger = live_predict.load_ledger_frame(ctx["season"], bootstrap, ctx["fixtures"])
            if model is None:
                model = load_model()
            pool, agreement = model_pool(ctx, gw, ledger, model, bootstrap)
            source = "model"
        best = best_squad_total(pool)
        cur = current_total(ids, pool)
        row = {
            "gw": int(gw),
            "kickoff": kickoff.get(int(gw)),
            "source": source,
            "n_players": int(len(pool)),
            "best_total": None if best is None else round(best, 4),
            "current_total": round(cur, 4),
            "expected_gain": None if best is None else round(best - cur, 4),
            "agreement": agreement,
        }
        plan["rows"].append(row)
    cands = [r for r in plan["rows"] if r["expected_gain"] is not None]
    if cands:
        best_row = sorted(cands, key=lambda r: (-r["expected_gain"], r["gw"]))[0]
        plan["recommendation"] = best_row
    return plan
