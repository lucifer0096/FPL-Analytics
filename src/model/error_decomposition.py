"""Permanent subgroup error decomposition for the walk-forward (Muse issue #25).

Dev Garg's TrialGate evaluation of the GW1-16 walk-forward export found the
model wins big on players who played (MAE 1.9756 vs naive 2.2756) but loses
on did-not-play rows (0.4702 vs 0.3341). This module makes that decomposition
permanent in the scorecard so subgroup weaknesses are visible without an
external tool: MAE by participation, position, price band, minutes bucket
and home/away, model vs naive, computed from the *same* expanding-window
walk-forward as ``walkforward.py`` / the TrialGate export (no model changes).

Output: ``data/scorecard/error_decomposition_2026-27.json``, labelled
``walk_forward`` and kept strictly separate from live snapshot scoring.

Run with:
    python src/model/error_decomposition.py [--max-gw 16] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import walkforward  # noqa: E402

TRIALGATE_REFERENCE = {
    "source": "Dev Garg TrialGate subgroup split of data/exports/trialgate/trialgate_export.csv",
    "played": {"n": 4936, "model_mae": 1.9756, "naive_mae": 2.2756},
    "did_not_play": {"n": 5700, "model_mae": 0.4702, "naive_mae": 0.3341},
}


def price_band(value) -> str:
    """FPL `value` is price x10 (40 = £4.0m). Fixed, documented bands."""
    price = float(value) / 10.0
    if price < 5.0:
        return "<5.0"
    if price < 7.0:
        return "5.0-6.9"
    if price < 9.0:
        return "7.0-8.9"
    return "9.0+"


def minutes_bucket(minutes) -> str:
    m = int(minutes)
    if m == 0:
        return "0 (DNP)"
    if m < 60:
        return "1-59"
    return "60+"


def collect_walkforward_rows(base_dir: str = None, max_gw: int = 16) -> pd.DataFrame:
    """Row-level walk-forward predictions with subgroup features attached.

    Uses ``walkforward.evaluate_gw`` unchanged; rows align with that function's
    internal val_rows order (``live_feat[live_feat.GW == k]``).
    """
    hist, _live_raw, live_feat, _fixtures_df = walkforward.load_inputs(base_dir)
    frames = []
    for k in range(1, max_gw + 1):
        val_rows = live_feat[live_feat["GW"] == k]
        if val_rows.empty:
            continue
        result = walkforward.evaluate_gw(hist, live_feat, k)
        preds = np.asarray(result["_preds"], dtype=float)
        if len(val_rows) != len(preds):
            raise RuntimeError(f"GW{k}: row alignment mismatch")
        frames.append(
            pd.DataFrame(
                {
                    "gameweek": int(k),
                    "prediction": preds,
                    "actual": np.asarray(result["_y_true"], dtype=float),
                    "baseline": np.asarray(result["_naive"], dtype=float),
                    "minutes": val_rows["minutes"].to_numpy(dtype=int),
                    "position": val_rows["position"].astype(str).to_numpy(),
                    "price_band": [price_band(v) for v in val_rows["value"]],
                    "was_home": val_rows["was_home"].to_numpy(dtype=bool),
                }
            )
        )
    if not frames:
        raise RuntimeError("no walk-forward rows generated")
    return pd.concat(frames, ignore_index=True)


def _group_stats(group: pd.DataFrame) -> dict:
    model_mae = float(np.mean(np.abs(group["actual"] - group["prediction"])))
    naive_mae = float(np.mean(np.abs(group["actual"] - group["baseline"])))
    return {
        "n": int(len(group)),
        "model_mae": round(model_mae, 4),
        "naive_mae": round(naive_mae, 4),
        "delta_model_minus_naive": round(model_mae - naive_mae, 4),
    }


def subgroup_decomposition(rows: pd.DataFrame) -> dict:
    """MAE by participation / position / price band / minutes bucket / venue."""
    rows = rows.copy()
    rows["played"] = rows["minutes"] > 0
    decompositions = {
        "participation": {
            "played": _group_stats(rows[rows["played"]]),
            "did_not_play": _group_stats(rows[~rows["played"]]),
        },
        "position": {str(k): _group_stats(g) for k, g in rows.groupby("position")},
        "price_band": {str(k): _group_stats(g) for k, g in rows.groupby("price_band")},
        "minutes_bucket": {
            str(k): _group_stats(g) for k, g in rows.groupby(rows["minutes"].map(minutes_bucket))
        },
        "venue": {
            "home": _group_stats(rows[rows["was_home"]]),
            "away": _group_stats(rows[~rows["was_home"]]),
        },
    }
    return {
        "label": "walk_forward",
        "season": "2026-27",
        "n": int(len(rows)),
        "pooled": _group_stats(rows),
        "decompositions": decompositions,
        "trialgate_reference": TRIALGATE_REFERENCE,
        "honesty_rules": [
            "Walk-forward subgroup MAEs come from the same expanding-window GW1-16 evaluation as data/exports/trialgate/trialgate_export.csv; no model changes.",
            "Subgroups are evaluations of walk-forward predictions, never live pre-deadline snapshot results; live scoring stays in the separate live block.",
            "delta_model_minus_naive < 0 means the model beat the naive baseline in that subgroup.",
        ],
    }


def build_and_write(base_dir: str = None, max_gw: int = 16, out_path: str = None) -> dict:
    rows = collect_walkforward_rows(base_dir=base_dir, max_gw=max_gw)
    payload = subgroup_decomposition(rows)
    base_dir = base_dir or walkforward._default_base_dir()
    out_path = out_path or os.path.join(base_dir, "data", "scorecard", "error_decomposition_2026-27.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gw", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = build_and_write(max_gw=args.max_gw, out_path=args.out)
    print(f"n={payload['n']} pooled={payload['pooled']}")
    for name, groups in payload["decompositions"].items():
        print(name, {k: (v["n"], v["model_mae"], v["naive_mae"]) for k, v in groups.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
