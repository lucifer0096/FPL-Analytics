"""Price-change predictor from transfer velocity (Muse issue #31).

Issue #31 asks: predict likely price rises/falls from transfers in/out
velocity vs thresholds, show on the Price Changes tab with confidence and
the historical hit rate, labelled estimate.

Design (honest, display-only, never feeds xP):

- Velocity per player = ``transfers_in_event - transfers_out_event``
  (FPL's own per-snapshot transfer counts; the current bootstrap's event
  counts are the velocity signal for the current snapshot).
- Threshold: a player is signalled when |velocity| >= 1, direction =
  velocity > 0 -> "Rise", velocity < 0 -> "Fall".
- Historical hit rate: backtest over consecutive committed bootstrap
  snapshots. For each player present in two consecutive snapshots, the
  velocity from the earlier snapshot is compared with the realized price
  move (now_cost difference) to the later snapshot: among velocity >= +1,
  the fraction whose realized move was a rise; among velocity <= -1, the
  fraction whose realized move was a fall.
- The current predictions use the latest available bootstrap snapshot's
  element velocities. Labels say "likely", never "guaranteed": prices
  also move from FPL's own price-change algorithm, so the hit rates are
  well below 100%.

Usage: ``import price_velocity; report = price_velocity.build_report()``
"""

from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def default_base_dir() -> str:
    return os.path.abspath(os.path.join(_HERE, "..", ".."))


def snapshot_paths(base_dir: str | None = None) -> list[str]:
    """All committed bootstrap snapshot paths, sorted oldest first."""
    base = base_dir or default_base_dir()
    pattern = os.path.join(base, "data", "raw", "*", "bootstrap", "bootstrap_*.json")
    return sorted(glob.glob(pattern))


def element_velocity(element: dict) -> int:
    """Net transfer velocity of one bootstrap element (in - out event counts)."""
    return int(element.get("transfers_in_event") or 0) - int(element.get("transfers_out_event") or 0)


def position_of(element: dict) -> str | None:
    return POSITION_MAP.get(element.get("element_type"))


def backtest_hit_rates(paths: list[str]) -> dict:
    """Backtest over consecutive snapshot pairs.

    Returns {"rise": {"n": int, "hit": int, "rate": float},
             "fall": {...}, "windows": int}.
    """
    rise = {"n": 0, "hit": 0}
    fall = {"n": 0, "hit": 0}
    windows = 0
    maps = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        maps.append({e["id"]: e for e in d.get("elements", [])})
    for prev, curr in zip(maps, maps[1:]):
        windows += 1
        for pid, a in prev.items():
            if pid not in curr:
                continue
            v = element_velocity(a)
            if v >= 1:
                rise["n"] += 1
                b = curr[pid]
                if (b.get("now_cost") or 0) > (a.get("now_cost") or 0):
                    rise["hit"] += 1
            elif v <= -1:
                fall["n"] += 1
                b = curr[pid]
                if (b.get("now_cost") or 0) < (a.get("now_cost") or 0):
                    fall["hit"] += 1
    return {
        "rise": {**rise, "rate": round(rise["hit"] / rise["n"], 4) if rise["n"] else None},
        "fall": {**fall, "rate": round(fall["hit"] / fall["n"], 4) if fall["n"] else None},
        "windows": windows,
    }


def load_latest_snapshot(base_dir: str | None = None) -> dict | None:
    """The latest bootstrap snapshot dict (data/raw/...), falling back to
    the committed data/dashboard_bootstrap.json."""
    base = base_dir or default_base_dir()
    paths = snapshot_paths(base)
    if paths:
        with open(paths[-1], encoding="utf-8") as f:
            return json.load(f)
    fb = os.path.join(base, "data", "dashboard_bootstrap.json")
    if os.path.exists(fb):
        with open(fb, encoding="utf-8") as f:
            return json.load(f)
    return None


def current_elements(base_dir: str | None = None) -> list[dict]:
    """Elements of the latest bootstrap snapshot (data/raw/...), falling
    back to the committed data/dashboard_bootstrap.json."""
    d = load_latest_snapshot(base_dir)
    return d.get("elements", []) if d else []


def predict_velocity(elements: list[dict], threshold: int = 1, team_by_id: dict | None = None) -> pd.DataFrame:
    """Rows for players with |velocity| >= threshold.

    Columns: player_id, name, position, team, velocity, predicted
    ("Rise" when velocity > 0, "Fall" when velocity < 0).
    ``team_by_id`` maps team ids to team names (from the snapshot's
    "teams"); without it the raw team id is shown.
    """
    rows = []
    for e in elements:
        v = element_velocity(e)
        if abs(v) < threshold:
            continue
        name = ""
        if e.get("first_name") or e.get("second_name"):
            name = f"{e.get('first_name') or ''} {e.get('second_name') or ''}".strip()
        elif e.get("web_name"):
            name = e["web_name"]
        team = e.get("team")
        if team_by_id is not None and team in team_by_id:
            team = team_by_id[team]
        rows.append({
            "player_id": int(e["id"]),
            "name": name or f"Player {e['id']}",
            "position": position_of(e),
            "team": team,
            "velocity": v,
            "predicted": "Rise" if v > 0 else "Fall",
        })
    cols = ["player_id", "name", "position", "team", "velocity", "predicted"]
    return pd.DataFrame(rows, columns=cols)


def build_report(base_dir: str | None = None) -> dict:
    """Full report: backtest hit rates + current velocity predictions."""
    base = base_dir or default_base_dir()
    paths = snapshot_paths(base)
    bt = backtest_hit_rates(paths)
    snap = load_latest_snapshot(base)
    elements = snap.get("elements", []) if snap else []
    team_by_id = {t["id"]: t["name"] for t in snap.get("teams", [])} if snap else None
    preds = predict_velocity(elements, team_by_id=team_by_id)
    return {
        "base_dir": base,
        "backtest": bt,
        "predictions": preds,
        "threshold": 1,
        "assumptions": [
            "Velocity per player = transfers_in_event - transfers_out_event (FPL's own event counts).",
            "A player is signalled when |velocity| >= 1; direction is velocity > 0 -> Rise, velocity < 0 -> Fall.",
            "The confidence/historical hit rate comes from a backtest over consecutive committed bootstrap snapshots (realized now_cost moves between snapshots).",
            "Labels say 'likely', never 'guaranteed': prices also move from FPL's own price-change algorithm, so hit rates are below 100%.",
        ],
    }
