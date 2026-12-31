"""Conformal prediction intervals for xP (Muse issue #21).

Split-style conformal intervals around the point prediction, calibrated on
walk-forward residuals with an expanding window: the interval used for
gameweek k is built only from residuals of gameweeks < k (the same
leakage discipline as the walk-forward itself). The headline 80% interval
uses the 10th/90th percentiles of signed residuals (actual - prediction).

Honesty labelling: these intervals are calibrated on *walk-forward*
(backtest) residuals. They are not live-verified until GW18+ snapshot
scoring (#22) accumulates scored live residuals; the dashboard labels
them as walk-forward-calibrated wherever shown.

Run with:
    python src/model/conformal.py [--alpha 0.2] [--csv PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(_HERE, "..", ".."))
DEFAULT_CSV = os.path.join(BASE_DIR, "data", "exports", "trialgate", "trialgate_export.csv")
DEFAULT_OUT = os.path.join(BASE_DIR, "data", "scorecard", "conformal_2026-27.json")


def residual_quantiles(residuals: np.ndarray, alpha: float = 0.2) -> tuple[float, float]:
    """(lower, upper) residual quantiles for a (1-alpha) interval."""
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    lo, hi = np.nanquantile(np.asarray(residuals, dtype=float), [lo_q, hi_q])
    return float(lo), float(hi)


# Prediction bands (known pre-match). Residual spread grows with predicted
# points, and the pooled interval is dominated by did-not-play rows at 0 --
# banding by prediction fixes the played/DNP coverage split leakage-free.
PREDICTION_BANDS = [(0.0, 0.5, "0-0.5"), (0.5, 1.5, "0.5-1.5"), (1.5, 3.0, "1.5-3"), (3.0, float("inf"), "3+")]


def band_for_prediction(prediction: float) -> str:
    for lo, hi, label in PREDICTION_BANDS:
        if lo <= float(prediction) < hi:
            return label
    return PREDICTION_BANDS[-1][2]


def banded_quantiles(rows: pd.DataFrame, alpha: float = 0.2) -> dict:
    """Residual quantiles per prediction band (fallback: pooled quantiles)."""
    residuals = (rows["actual"].astype(float) - rows["prediction"].astype(float)).to_numpy()
    pooled_lo, pooled_hi = residual_quantiles(residuals, alpha=alpha)
    out = {}
    bands = rows["prediction"].astype(float).map(band_for_prediction)
    for _lo, _hi, label in PREDICTION_BANDS:
        band_resid = residuals[bands.to_numpy() == label]
        if len(band_resid) >= 50:
            q_lo, q_hi = residual_quantiles(band_resid, alpha=alpha)
        else:
            q_lo, q_hi = pooled_lo, pooled_hi
        out[label] = {"q_lo": round(q_lo, 4), "q_hi": round(q_hi, 4), "n": int(len(band_resid))}
    return out


def prediction_interval(prediction: float, quantiles: tuple[float, float]) -> tuple[float, float]:
    """Interval around a point prediction, clipped at 0 from below (points can't be negative)."""
    lo_q, hi_q = quantiles
    return max(0.0, float(prediction) + lo_q), max(0.0, float(prediction) + hi_q)


def expanding_coverage(rows: pd.DataFrame, alpha: float = 0.2) -> dict:
    """Verify coverage walk-forward style: GW k's interval uses only GW<k residuals.

    ``rows`` needs gameweek/actual/prediction (and optionally played for the
    subgroup coverage breakdown).
    """
    rows = rows.copy()
    rows["residual"] = rows["actual"].astype(float) - rows["prediction"].astype(float)
    per_gw = {}
    covered = np.zeros(len(rows), dtype=bool)
    rows = rows.reset_index(drop=True)
    for gw in sorted(rows["gameweek"].unique()):
        past = rows[rows["gameweek"] < gw]
        current_idx = rows.index[rows["gameweek"] == gw]
        if len(past) < 50:
            per_gw[int(gw)] = {"n": int(len(current_idx)), "coverage": None, "note": "insufficient prior residuals"}
            continue
        lo_q, hi_q = residual_quantiles(past["residual"].to_numpy(), alpha=alpha)
        lo = np.clip(rows.loc[current_idx, "prediction"].to_numpy(dtype=float) + lo_q, 0, None)
        hi = np.clip(rows.loc[current_idx, "prediction"].to_numpy(dtype=float) + hi_q, 0, None)
        actual = rows.loc[current_idx, "actual"].to_numpy(dtype=float)
        hit = (actual >= lo) & (actual <= hi)
        covered[current_idx] = hit
        per_gw[int(gw)] = {
            "n": int(len(current_idx)),
            "coverage": round(float(np.mean(hit)), 4),
            "q_lo": round(lo_q, 4),
            "q_hi": round(hi_q, 4),
        }

    # Banded variant: quantiles per prediction band from prior GWs only.
    banded_covered = covered.copy()
    banded_ok = np.zeros(len(rows), dtype=bool)
    for gw in sorted(rows["gameweek"].unique()):
        past = rows[rows["gameweek"] < gw]
        current_idx = rows.index[rows["gameweek"] == gw]
        if len(past) < 50:
            continue
        past_band_q = {}
        past_resid = past["residual"].to_numpy()
        pooled_q = residual_quantiles(past_resid, alpha=alpha)
        past_bands = past["prediction"].astype(float).map(band_for_prediction).to_numpy()
        for _lo, _hi, label in PREDICTION_BANDS:
            band_resid = past_resid[past_bands == label]
            past_band_q[label] = residual_quantiles(band_resid, alpha=alpha) if len(band_resid) >= 50 else pooled_q
        for idx in current_idx:
            pred = float(rows.loc[idx, "prediction"])
            b_lo, b_hi = past_band_q[band_for_prediction(pred)]
            lo = max(0.0, pred + b_lo)
            hi = max(0.0, pred + b_hi)
            actual = float(rows.loc[idx, "actual"])
            banded_covered[idx] = lo <= actual <= hi
            banded_ok[idx] = True

    scored_mask = rows["gameweek"].map(lambda g: per_gw.get(int(g), {}).get("coverage") is not None)
    overall = float(np.mean(covered[scored_mask])) if scored_mask.any() else None
    subgroup = {}
    if "played" in rows.columns:
        for name, mask in (("played", rows["played"] == 1), ("did_not_play", rows["played"] == 0)):
            m = mask & scored_mask
            if m.any():
                subgroup[name] = {"n": int(m.sum()), "coverage": round(float(np.mean(covered[m])), 4)}
    banded_subgroup = {}
    if "played" in rows.columns:
        for name, mask in (("played", rows["played"] == 1), ("did_not_play", rows["played"] == 0)):
            m = mask & banded_ok
            if m.any():
                banded_subgroup[name] = {"n": int(m.sum()), "coverage": round(float(np.mean(banded_covered[m])), 4)}
    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "expanding_coverage": round(overall, 4) if overall is not None else None,
        "per_gameweek": per_gw,
        "subgroup_coverage": subgroup,
        "banded_expanding_coverage": round(float(np.mean(banded_covered[banded_ok])), 4) if banded_ok.any() else None,
        "banded_subgroup_coverage": banded_subgroup,
    }


def build_conformal_block(rows: pd.DataFrame, alpha: float = 0.2) -> dict:
    residuals = (rows["actual"].astype(float) - rows["prediction"].astype(float)).to_numpy()
    lo_q, hi_q = residual_quantiles(residuals, alpha=alpha)
    coverage = expanding_coverage(rows, alpha=alpha)
    return {
        "label": "walk_forward_calibration",
        "season": "2026-27",
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "source": "GW1-16 walk-forward residuals (data/exports/trialgate/trialgate_export.csv)",
        "n_calibration_rows": int(len(rows)),
        "residual_quantiles": {"q_lo": round(lo_q, 4), "q_hi": round(hi_q, 4)},
        "expanding_coverage": coverage["expanding_coverage"],
        "per_gameweek_coverage": coverage["per_gameweek"],
        "subgroup_coverage": coverage["subgroup_coverage"],
        "band_quantiles": banded_quantiles(rows, alpha=alpha),
        "banded_expanding_coverage": coverage["banded_expanding_coverage"],
        "banded_subgroup_coverage": coverage["banded_subgroup_coverage"],
        "honesty_rules": [
            "Intervals are calibrated on walk-forward (backtest) residuals with an expanding window; they are not live-verified yet.",
            "Coverage is verified on GW2-16 walk-forward rows (GW1 has no prior residuals).",
            "Interval lower bound is clipped at 0 because FPL points cannot be negative.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows = pd.read_csv(args.csv)
    block = build_conformal_block(rows, alpha=args.alpha)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(block, f, indent=2, sort_keys=True)
    print(f"target={block['target_coverage']} expanding_coverage={block['expanding_coverage']}")
    print(f"subgroup_coverage={block['subgroup_coverage']}")
    print(f"banded={block['banded_expanding_coverage']} banded_subgroup={block['banded_subgroup_coverage']}")
    print(f"quantiles={block['residual_quantiles']} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
