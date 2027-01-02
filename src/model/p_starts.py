"""P(starts) availability model -- DISPLAY ONLY (Muse issue #29).

The two-stage points model (P(appear) x E[points|played]) was evaluated
and NOT adopted (experiment log E5); this module never feeds xP. It is a
transparent, leak-free heuristic probability that a player starts the
next gameweek, built only from information known before that gameweek:

- minutes trend: mean minutes over the previous 3 gameweeks (share of 90)
- last gameweek: started or not, minutes played
- turnaround: days since the player's previous kickoff (<3 days = fatigue)
- live adjustments (display time only): FPL chance_of_playing_next_round
  scales the raw score, injury/news flags cap it

Calibration: walk-forward rows from the collector's gw_history for
2026-27 (rounds >= 2; every feature is lagged, verified against the
feature table). Raw scores are bucket-mapped to empirical start/play
rates per bucket. Honest labelling: the bucket mapping is fitted on the
same walk-forward window it is evaluated on, so the reliability table is
a same-window calibration diagnostic, not an out-of-sample guarantee;
live accuracy accumulates via the scorecard live pipeline (#28).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Display badge thresholds (documented, Muse #29).
BADGES = [
    (0.75, "nailed-on"),
    (0.50, "likely"),
    (0.25, "rotation risk"),
    (0.0, "unlikely to start"),
]

# Raw-score bucket edges for the isotonic-style calibration mapping.
BUCKET_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]


def badge_for(p_start: float) -> str:
    for threshold, label in BADGES:
        if p_start >= threshold:
            return label
    return BADGES[-1][1]


def _share3(minutes_avg_last_3) -> float:
    if minutes_avg_last_3 is None or (isinstance(minutes_avg_last_3, float) and pd.isna(minutes_avg_last_3)):
        return 0.0
    return float(np.clip(float(minutes_avg_last_3) / 90.0, 0, 1))


def raw_p_start(minutes_avg_last_3, started_last, turnaround_days) -> float:
    """Deterministic raw P(start) from lagged minutes features."""
    share3 = _share3(minutes_avg_last_3)
    p = 0.05 + 0.75 * share3 + 0.08 * (1.0 if started_last else 0.0)
    if turnaround_days is not None and not pd.isna(turnaround_days) and turnaround_days < 3:
        p -= 0.08
    return float(np.clip(p, 0.01, 0.99))


def raw_p_play(minutes_avg_last_3, started_last, turnaround_days) -> float:
    """Deterministic raw P(plays at all) from the same lagged features."""
    share3 = _share3(minutes_avg_last_3)
    p = 0.25 + 0.60 * share3 + 0.08 * (1.0 if started_last else 0.0)
    if turnaround_days is not None and not pd.isna(turnaround_days) and turnaround_days < 3:
        p -= 0.05
    return float(np.clip(p, 0.01, 0.99))


def apply_live_adjustment(p_raw: float, chance_pct=None, has_news: bool = False,
                          status_ok: bool = True) -> float:
    """Display-time availability adjustment (documented caps, #29)."""
    p = float(p_raw)
    if chance_pct is not None and not pd.isna(chance_pct):
        p *= float(np.clip(chance_pct, 0, 100)) / 100.0
    if has_news:
        p = min(p, 0.49)
    if not status_ok:
        p = min(p, 0.05)
    return float(np.clip(p, 0.0, 0.99))


def bucket_map(p_raw: float, buckets: list) -> float:
    """Map a raw score through fitted bucket empirical rates."""
    for b in buckets:
        if b["lo"] <= p_raw < b["hi"]:
            return float(b["observed_rate"])
    return float(buckets[-1]["observed_rate"]) if buckets else float(p_raw)


def _lagged_frame(history: pd.DataFrame) -> pd.DataFrame:
    g = history.sort_values(["element", "round"]).copy()
    g["minutes_avg_last_3"] = g.groupby("element")["minutes"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    g["started_last"] = g.groupby("element")["starts"].shift(1)
    g["minutes_last"] = g.groupby("element")["minutes"].shift(1)
    g["prev_kickoff"] = g.groupby("element")["kickoff_time"].shift(1)
    g["turnaround_days"] = (
        (g["kickoff_time"] - g["prev_kickoff"]).dt.total_seconds() / 86400.0)
    return g


def _reliability(p_raw: np.ndarray, target: np.ndarray) -> tuple[list, float]:
    rows = []
    for lo, hi in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        mask = (p_raw >= lo) & (p_raw < hi)
        n = int(mask.sum())
        rows.append({
            "lo": lo, "hi": hi, "n": n,
            "mean_predicted_raw": round(float(p_raw[mask].mean()), 4) if n else None,
            "observed_rate": round(float(target[mask].mean()), 4) if n else None,
        })
    brier = float(np.mean((p_raw - target) ** 2))
    return rows, brier


def build_calibration(history_path: str | None = None) -> dict:
    """Fit bucket calibration on walk-forward 2026-27 rows (rounds >= 2)."""
    path = history_path or os.path.join(
        BASE_DIR, "data", "raw", "2026-27", "gw_history.csv")
    history = pd.read_csv(path, parse_dates=["kickoff_time"])
    ev = _lagged_frame(history)
    ev = ev[ev["round"] >= 2].copy()
    ev["p_start_raw"] = [
        raw_p_start(m3, sl, td)
        for m3, sl, td in zip(ev["minutes_avg_last_3"], ev["started_last"],
                              ev["turnaround_days"])
    ]
    ev["p_play_raw"] = [
        raw_p_play(m3, sl, td)
        for m3, sl, td in zip(ev["minutes_avg_last_3"], ev["started_last"],
                              ev["turnaround_days"])
    ]
    y_start = (ev["starts"] > 0).astype(float).to_numpy()
    y_play = (ev["minutes"] > 0).astype(float).to_numpy()
    start_buckets, brier_start_raw = _reliability(
        np.array(ev["p_start_raw"]), y_start)
    play_buckets, brier_play_raw = _reliability(
        np.array(ev["p_play_raw"]), y_play)
    # Same-window calibrated Brier (mapping fitted on these rows -- labelled).
    p_start_cal = np.array([bucket_map(p, [
        {**b, "observed_rate": b["observed_rate"] if b["observed_rate"] is not None else b["lo"]}
        for b in start_buckets]) for p in ev["p_start_raw"]])
    return {
        "label": "walk_forward_calibration",
        "season": "2026-27",
        "window": f"rounds 2-{int(ev['round'].max())} (lagged features only)",
        "n_rows": int(len(ev)),
        "base_rate_start": round(float(y_start.mean()), 4),
        "base_rate_play": round(float(y_play.mean()), 4),
        "brier_start_raw": round(brier_start_raw, 4),
        "brier_play_raw": round(brier_play_raw, 4),
        "brier_start_bucket_calibrated_same_window": round(
            float(np.mean((p_start_cal - y_start) ** 2)), 4),
        "reliability_start": start_buckets,
        "reliability_play": play_buckets,
        "badges": [{"min_p_start": t, "label": label} for t, label in BADGES],
        "honesty_rules": [
            "Display only: never feeds xP (two-stage points model was a no-ship, E5).",
            "Features are lagged (previous gameweeks only); no target-GW leakage.",
            "Bucket mapping fitted on the same walk-forward window it is evaluated on "
            "(same-window calibrated Brier is labelled as such, not out-of-sample).",
            "Live chance/news/status adjustments are documented caps applied at display time.",
        ],
        "features_as_of_round": int(ev["round"].max()),
    }


def latest_lag_features(history_path: str | None = None) -> dict:
    """Most-recent lag features per player (for the next-GW display)."""
    path = history_path or os.path.join(
        BASE_DIR, "data", "raw", "2026-27", "gw_history.csv")
    if not os.path.exists(path):
        return {}
    history = pd.read_csv(path, parse_dates=["kickoff_time"])
    g = _lagged_frame(history)
    latest = g.sort_values("round").groupby("element").tail(1)
    out = {}
    for _, r in latest.iterrows():
        out[int(r["element"])] = {
            "minutes_avg_last_3": float(r["minutes_avg_last_3"]) if pd.notna(r["minutes_avg_last_3"]) else 0.0,
            "started_last": bool(r["started_last"]) if pd.notna(r["started_last"]) else False,
            "minutes_last": float(r["minutes_last"]) if pd.notna(r["minutes_last"]) else 0.0,
            "turnaround_days": float(r["turnaround_days"]) if pd.notna(r["turnaround_days"]) else None,
            "as_of_round": int(r["round"]),
        }
    return out


def main() -> None:
    block = build_calibration()
    out_path = os.path.join(BASE_DIR, "data", "scorecard", "p_starts_2026-27.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(block, f, indent=2)
    print(f"wrote {out_path}: n={block['n_rows']} "
          f"P(start) base={block['base_rate_start']} "
          f"Brier raw={block['brier_start_raw']} "
          f"cal(same-window)={block['brier_start_bucket_calibrated_same_window']}")


if __name__ == "__main__":
    main()
