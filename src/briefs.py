"""Weekly Gameweek brief generated from the project's model and collector data.

Pure rendering/building helpers only (no network, no Streamlit) so the
scheduled collector can write a committed markdown brief per gameweek and the
dashboard can browse the same archive offline.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRIEFS_DIR = os.path.join(PROJECT_DIR, "data", "briefs")


def select_brief_gameweek(bootstrap: dict) -> tuple[int | None, str | None]:
    """Pick the next upcoming gameweek from FPL's own event flags. Falls back
    to the current/latest event if no upcoming event carries is_next."""
    events = bootstrap.get("events", [])
    event = next((e for e in events if e.get("is_next")), None)
    if event is None:
        event = next((e for e in events if e.get("is_current")), None)
    if event is None:
        unfinished = [e for e in events if not e.get("finished")]
        event = unfinished[0] if unfinished else (events[-1] if events else None)
    if event is None:
        return None, None
    return int(event["id"]), event.get("deadline_time")


def _team_fixture_map(fixtures_df: pd.DataFrame, bootstrap: dict, start_gw: int, n_gws: int) -> dict:
    """{team_name: [{gw, opponent, is_home, difficulty}, ...]} for the fixture
    window, using FPL's own published 1-5 difficulty ratings."""
    if fixtures_df is None or fixtures_df.empty or "event" not in fixtures_df.columns:
        return {}
    team_by_id = {int(t["id"]): t["name"] for t in bootstrap.get("teams", [])}
    fx = fixtures_df.copy()
    fx["event"] = pd.to_numeric(fx.get("event"), errors="coerce")
    window = fx[fx["event"].between(start_gw, start_gw + n_gws - 1)]
    if "kickoff_time" in window.columns:
        window = window.sort_values(["event", "kickoff_time"])
    out: dict[str, list] = {}
    for _, row in window.iterrows():
        try:
            gw = int(row["event"])
            home_id, away_id = int(row["team_h"]), int(row["team_a"])
        except (TypeError, ValueError):
            continue
        home, away = team_by_id.get(home_id), team_by_id.get(away_id)
        if home:
            out.setdefault(home, []).append({
                "gw": gw, "opponent": away or away_id, "is_home": True,
                "difficulty": row.get("team_h_difficulty"),
            })
        if away:
            out.setdefault(away, []).append({
                "gw": gw, "opponent": home or home_id, "is_home": False,
                "difficulty": row.get("team_a_difficulty"),
            })
    return out


def fixture_swings(
    fixtures_df: pd.DataFrame,
    bootstrap: dict,
    start_gw: int,
    n_gws: int = 5,
    top_n: int = 5,
) -> dict:
    """Easiest and hardest average fixture runs across the next ``n_gws``."""
    by_team = _team_fixture_map(fixtures_df, bootstrap, start_gw, n_gws)
    teams = [t["name"] for t in bootstrap.get("teams", [])]
    rows = []
    for team in teams:
        matches = by_team.get(team, [])
        difficulties = [float(m["difficulty"]) for m in matches if m.get("difficulty") is not None]
        if not difficulties:
            continue
        rows.append({
            "team": team,
            "matches": len(matches),
            "avg_difficulty": round(sum(difficulties) / len(difficulties), 2),
            "opponents": ", ".join(
                f"{'vs' if m['is_home'] else '@'} {m['opponent']} (GW{m['gw']}, {m['difficulty']})"
                for m in matches
            ),
        })
    rows.sort(key=lambda r: (r["avg_difficulty"], -r["matches"], r["team"]))
    return {
        "start_gw": start_gw,
        "end_gw": start_gw + n_gws - 1,
        "easiest": rows[:top_n],
        "hardest": list(reversed(rows[-top_n:])) if rows else [],
        "n_teams": len(rows),
    }


def blank_double_note(fixtures_df: pd.DataFrame, bootstrap: dict, start_gw: int, n_gws: int = 5) -> list[dict]:
    """Count fixtures per team in the window; 0 = blank, >1 = double."""
    if fixtures_df is None or fixtures_df.empty or "event" not in fixtures_df.columns:
        return []
    team_by_id = {int(t["id"]): t["name"] for t in bootstrap.get("teams", [])}
    fx = fixtures_df.copy()
    fx["event"] = pd.to_numeric(fx.get("event"), errors="coerce")
    window = fx[fx["event"].between(start_gw, start_gw + n_gws - 1)]
    affected = []
    for gw, group in window.groupby("event"):
        counts = pd.concat([group["team_h"], group["team_a"]]).value_counts()
        doubles = sorted(team_by_id[t] for t, c in counts.items() if c > 1 and int(t) in team_by_id)
        blanks = sorted(name for tid, name in team_by_id.items() if counts.get(tid, 0) == 0)
        if doubles or blanks:
            affected.append({"gw": int(gw), "doubles": doubles, "blanks": blanks})
    return sorted(affected, key=lambda r: r["gw"])


def price_moves(bootstrap: dict, top_n: int = 5) -> dict:
    """Biggest real price risers/fallers this season, from FPL's own
    cost_change_start field (tenths of a million)."""
    team_by_id = {int(t["id"]): t["name"] for t in bootstrap.get("teams", [])}
    rows = []
    for p in bootstrap.get("elements", []):
        change = p.get("cost_change_start") or 0
        if not change:
            continue
        try:
            change = float(change)
        except (TypeError, ValueError):
            continue
        rows.append({
            "name": f"{p.get('first_name', '')} {p.get('second_name', '')}".strip(),
            "position": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}.get(p.get("element_type"), "?"),
            "team": team_by_id.get(p.get("team")),
            "cost": round((p.get("now_cost") or 0) / 10.0, 1),
            "change": round(change / 10.0, 1),
            "net_transfers": (p.get("transfers_in_event") or 0) - (p.get("transfers_out_event") or 0),
        })
    risers = sorted([r for r in rows if r["change"] > 0], key=lambda r: (-r["change"], r["name"]))[:top_n]
    fallers = sorted([r for r in rows if r["change"] < 0], key=lambda r: (r["change"], r["name"]))[:top_n]
    return {"risers": risers, "fallers": fallers}


def _band_label(prediction: float) -> str:
    # Mirrors src/model/conformal.py PREDICTION_BANDS (duplicated here to keep
    # briefs dependency-free; keep in sync with conformal.py).
    if prediction < 0.5:
        return "0-0.5"
    if prediction < 1.5:
        return "0.5-1.5"
    if prediction < 3.0:
        return "1.5-3"
    return "3+"


def captaincy_board(predictions_df: pd.DataFrame, top_n: int = 5, band_quantiles: dict | None = None) -> list[dict]:
    if predictions_df is None or predictions_df.empty:
        return []
    if "predicted_points" not in predictions_df.columns:
        return []
    df = predictions_df.copy()
    df["predicted_points"] = pd.to_numeric(df["predicted_points"], errors="coerce").fillna(0.0)
    df = df.sort_values("predicted_points", ascending=False).head(top_n)
    out = []
    for _, row in df.iterrows():
        def _opt(key):
            value = row.get(key)
            return None if pd.isna(value) else round(float(value), 2)
        entry = {
            "player_id": int(row["player_id"]) if pd.notna(row.get("player_id")) else None,
            "name": row.get("name"),
            "position": row.get("position"),
            "team": row.get("team"),
            "cost": _opt("cost"),
            "model_xp": round(float(row["predicted_points"]), 2),
            "naive": _opt("naive_baseline"),
            "fpl_ep_next": _opt("fpl_ep_next"),
            "fixture_difficulty": _opt("fixture_difficulty"),
            "was_home": bool(row.get("was_home")) if pd.notna(row.get("was_home")) else None,
            "opponent": row.get("opponent_team"),
        }
        if band_quantiles:
            q = band_quantiles.get(_band_label(float(row["predicted_points"])))
            if q:
                lo = max(0.0, float(row["predicted_points"]) + float(q["q_lo"]))
                hi = max(0.0, float(row["predicted_points"]) + float(q["q_hi"]))
                entry["xp_interval"] = f"{lo:.2f}–{hi:.2f}"
        out.append(entry)
    return out


def _load_band_quantiles() -> dict | None:
    """Band quantiles from the committed scorecard conformal block (#21), if present."""
    import json as _json
    path = os.path.join(PROJECT_DIR, "data", "scorecard", "scorecard.json")
    try:
        with open(path, encoding="utf-8") as f:
            bands = ((_json.load(f).get("conformal") or {}).get("band_quantiles") or None)
        return bands or None
    except Exception:
        return None


def build_brief_data(
    season: str,
    gw: int,
    bootstrap: dict,
    fixtures_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    generated_at: str | None = None,
    fixture_window: int = 5,
    band_quantiles: dict | None = None,
) -> dict:
    if band_quantiles is None:
        band_quantiles = _load_band_quantiles()
    deadline = None
    for event in bootstrap.get("events", []):
        if int(event.get("id", -1)) == int(gw):
            deadline = event.get("deadline_time")
            break
    return {
        "season": season,
        "gw": int(gw),
        "deadline_time": deadline,
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "captaincy": captaincy_board(predictions_df, band_quantiles=band_quantiles),
        "fixtures": fixture_swings(fixtures_df, bootstrap, int(gw), n_gws=fixture_window),
        "blank_doubles": blank_double_note(fixtures_df, bootstrap, int(gw), n_gws=fixture_window),
        "prices": price_moves(bootstrap),
        "chip_windows": bootstrap.get("chips", []),
    }


def _fmt(value, digits=2):
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def render_brief_markdown(data: dict) -> str:
    """Render the brief to deterministic markdown. Every number comes from the
    supplied collector/model data; absent data is shown as an honest note."""
    season = data["season"]
    gw = data["gw"]
    lines = [f"# FPL Weekly Brief — {season} · Gameweek {gw}", ""]
    meta = [f"Generated {data.get('generated_at', 'unknown time')}"]
    if data.get("deadline_time"):
        meta.append(f"Deadline {data['deadline_time']}")
    lines.append("> " + " · ".join(meta))
    lines.append(">")
    lines.append("> Data: collected FPL bootstrap/fixtures + this project's LightGBM xP model. "
                 "Predictions are decision support, not guarantees.")
    lines.append("")

    lines.append("## Captaincy")
    capt = data.get("captaincy") or []
    if not capt:
        lines.append("Model xP predictions are unavailable for this gameweek's snapshot.")
    else:
        lines.append("Top model xP candidates for the upcoming gameweek:")
        lines.append("")
        has_interval = any(row.get("xp_interval") for row in capt)
        if has_interval:
            lines.append("| Player | Pos | Team | Price (£m) | Model xP | xP 80% interval | Naive | FPL ep_next | Fixture |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
        else:
            lines.append("| Player | Pos | Team | Price (£m) | Model xP | Naive | FPL ep_next | Fixture |")
            lines.append("|---|---|---|---:|---:|---:|---:|---|")
        for row in capt:
            fixture = "—"
            if row.get("fixture_difficulty") is not None:
                fixture = f"{'vs' if row.get('was_home') else '@'} {row.get('opponent') or '?'} ({_fmt(row['fixture_difficulty'], 0)})"
            interval_cell = f" | {row['xp_interval']}" if has_interval else ""
            lines.append(
                f"| {row.get('name')} | {row.get('position')} | {row.get('team')} | "
                f"{_fmt(row.get('cost'), 1)} | {_fmt(row.get('model_xp'))}{interval_cell} | "
                f"{_fmt(row.get('naive'))} | {_fmt(row.get('fpl_ep_next'))} | {fixture} |"
            )
    lines.append("")

    fx = data.get("fixtures") or {}
    lines.append(f"## Fixture swings (GW{fx.get('start_gw', gw)}–GW{fx.get('end_gw', gw + 4)})")
    easiest = fx.get("easiest") or []
    hardest = fx.get("hardest") or []
    if not easiest:
        lines.append("No fixture difficulty data available for the window.")
    else:
        lines.append("Average FPL fixture difficulty across the next "
                     f"{fx.get('end_gw', gw + 4) - fx.get('start_gw', gw) + 1} gameweeks "
                     f"(1 = easiest, 5 = hardest; {fx.get('n_teams', 0)} teams with fixtures):")
        lines.append("")
        lines.append("**Easiest runs**")
        lines.append("")
        for row in easiest:
            lines.append(f"- **{row['team']}** — avg {row['avg_difficulty']:.2f}: {row['opponents']}")
        lines.append("")
        lines.append("**Hardest runs**")
        lines.append("")
        for row in hardest:
            lines.append(f"- **{row['team']}** — avg {row['avg_difficulty']:.2f}: {row['opponents']}")
    lines.append("")

    lines.append("## Price risers and fallers")
    prices = data.get("prices") or {}
    risers = prices.get("risers") or []
    fallers = prices.get("fallers") or []
    if not risers and not fallers:
        lines.append("No price movement recorded yet this season.")
    else:
        if risers:
            lines.append("**Risers** (season change, FPL `cost_change_start`)")
            lines.append("")
            for row in risers:
                lines.append(
                    f"- **{row['name']}** ({row['position']}, {row['team']}) — "
                    f"£{row['cost']:.1f}m ({row['change']:+.1f}), net GW transfers {row['net_transfers']:+d}"
                )
            lines.append("")
        if fallers:
            lines.append("**Fallers**")
            lines.append("")
            for row in fallers:
                lines.append(
                    f"- **{row['name']}** ({row['position']}, {row['team']}) — "
                    f"£{row['cost']:.1f}m ({row['change']:+.1f}), net GW transfers {row['net_transfers']:+d}"
                )
    lines.append("")

    lines.append("## Chip timing")
    bd = data.get("blank_doubles") or []
    if bd:
        for item in bd:
            bits = []
            if item.get("doubles"):
                bits.append("double: " + ", ".join(item["doubles"]))
            if item.get("blanks"):
                bits.append("blank: " + ", ".join(item["blanks"]))
            lines.append(f"- GW{item['gw']} — " + "; ".join(bits))
        lines.append("")
        lines.append("Bench Boost is most valuable in a double gameweek; Free Hit is most useful "
                     "to navigate a blank. Confirm your own chip availability on the Chip Advisor tab.")
    else:
        window_end = (fx.get("end_gw") if fx else gw + 4)
        lines.append(
            f"No blank or double gameweeks are currently scheduled in GW{gw}–GW{window_end} "
            "(FPL's fixture list is even for every team in this window). Bench Boost, Triple "
            "Captain and Free Hit timing then depends on your own squad's fixtures — check the "
            "Chip Advisor tab; this note updates automatically when fixtures are rearranged."
        )
    chips = data.get("chip_windows") or []
    if chips:
        windows = sorted({
            f"{c.get('name')} GW{c.get('start_event')}–{c.get('stop_event')}"
            for c in chips if c.get("name") and c.get("start_event") is not None
        })
        if windows:
            lines.append("")
            lines.append("FPL chip windows in this bootstrap: " + "; ".join(windows) + ".")
    lines.append("")
    return "\n".join(lines)


def write_brief(briefs_dir: str, data: dict, overwrite: bool = True) -> tuple[bool, str]:
    """Write ``{briefs_dir}/{season}/gw{gw}.md``. Archive files for older
    gameweeks are never touched by callers; this helper simply targets one GW."""
    season = data["season"]
    gw = int(data["gw"])
    out_dir = os.path.join(briefs_dir, season)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"gw{gw}.md")
    if os.path.exists(path) and not overwrite:
        return False, path
    text = render_brief_markdown(data)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return False, path
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return True, path


def list_briefs(briefs_dir: str = None) -> list[dict]:
    """Browse the committed archive, newest season/gameweek first."""
    base = briefs_dir or BRIEFS_DIR
    if not os.path.isdir(base):
        return []
    entries = []
    for season in sorted(os.listdir(base)):
        season_dir = os.path.join(base, season)
        if not os.path.isdir(season_dir):
            continue
        for fname in os.listdir(season_dir):
            if not (fname.startswith("gw") and fname.endswith(".md")):
                continue
            try:
                gw = int(fname[2:-3])
            except ValueError:
                continue
            entries.append({
                "season": season,
                "gw": gw,
                "path": os.path.join(season_dir, fname),
                "label": f"{season} · GW{gw}",
            })
    entries.sort(key=lambda e: (e["season"], e["gw"]), reverse=True)
    return entries


def read_brief(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()
