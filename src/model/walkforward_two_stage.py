"""Two-stage walk-forward A/B vs the single-stage model (Muse issue #20).

Stage 1: P(plays) classifier (minutes > 0). Stage 2: points-given-played
regressor trained on played rows only. Final xP = P(plays) x E[points|plays],
clipped at 0 -- the combination already used by ``train.py``/``xp_experiments``
(E4 there was a *blend* of single- and two-stage on the backtest split; this
evaluates the pure two-stage on the GW1-16 walk-forward, identical folds and
observations to W1 / the TrialGate export).

Pre-registered decision rule (docs/EXPERIMENT_LOG.md E5, fixed before running):
ship as production candidate only if pooled walk-forward MAE beats the
single-stage 1.1685 AND played-subgroup MAE is no worse than 1.9756 + 0.05.
Otherwise keep the current model and report honestly.

Also reports appearance-probability calibration by decile (predicted P(plays)
vs observed played rate) pooled over GW1-16.

Run with:
    python src/model/walkforward_two_stage.py [--max-gw 16] [--out PATH]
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

import train  # noqa: E402
import walkforward  # noqa: E402

SINGLE_STAGE_POOLED_MAE = 1.1685
SINGLE_STAGE_PLAYED_MAE = 1.9756
PLAYED_TOLERANCE = 0.05


def evaluate_gw_two_stage(hist: pd.DataFrame, live_feat: pd.DataFrame, k: int) -> dict:
    """Retrain both stages on everything known before GW k; predict GW k rows."""
    val_rows = live_feat[live_feat["GW"] == k]
    if val_rows.empty:
        raise ValueError(f"no rows for GW {k}")
    past_rows = live_feat[live_feat["GW"] < k]
    train_rows = pd.concat([hist, past_rows], ignore_index=True)
    # Derive unconditionally: hist carries `played`, live_feat rows do not,
    # so the concat above leaves NaN for current-season rows.
    train_rows = train_rows.copy()
    train_rows["played"] = (train_rows["minutes"] > 0).astype(int)
    X_train = train.prepare_x(train_rows)
    played_train = train_rows["played"].astype(int)
    play_clf = train.train_play_classifier(X_train, played_train)
    X_val = train.prepare_x(val_rows)
    proba = play_clf.predict_proba(X_val)[:, 1]

    played_mask = played_train == 1
    X_played = X_train[played_mask]
    y_played = train_rows.loc[played_mask, train.TARGET_COLUMN].astype(float)
    points_model = train.train_points_given_played(X_played, y_played)
    points_pred = np.clip(points_model.predict(X_val), 0, None)
    preds = np.clip(proba * points_pred, 0, None)

    y_true = val_rows[train.TARGET_COLUMN].to_numpy(dtype=float)
    naive = walkforward.naive_baseline_for(val_rows).to_numpy(dtype=float)
    single = walkforward.evaluate_gw(hist, live_feat, k)
    return {
        "gw": int(k),
        "n": int(len(val_rows)),
        "model_mae": round(walkforward._mae(y_true, preds), 4),
        "naive_mae": round(walkforward._mae(y_true, naive), 4),
        "single_mae": single["model_mae"],
        "_preds": preds,
        "_proba": proba,
        "_y_true": y_true,
        "_naive": naive,
        "_single_preds": np.asarray(single["_preds"], dtype=float),
        "_val_rows": val_rows,
    }


def calibration_by_decile(y_played: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Reliability table: predicted P(plays) mean vs observed rate per decile."""
    edges = np.quantile(proba, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    rows = []
    for b in range(n_bins):
        mask = (proba >= edges[b]) & (proba < edges[b + 1]) if b < n_bins - 1 else (proba >= edges[b]) & (proba <= edges[b + 1])
        if not mask.any():
            continue
        rows.append({
            "decile": b + 1,
            "n": int(mask.sum()),
            "predicted_play_rate": round(float(np.mean(proba[mask])), 4),
            "observed_play_rate": round(float(np.mean(y_played[mask])), 4),
        })
    return rows


def run_two_stage_walkforward(base_dir: str = None, max_gw: int = 16) -> dict:
    hist, _live_raw, live_feat, _fixtures_df = walkforward.load_inputs(base_dir)
    results = []
    for k in range(1, max_gw + 1):
        if live_feat[live_feat["GW"] == k].empty:
            continue
        results.append(evaluate_gw_two_stage(hist, live_feat, k))

    y_true = np.concatenate([r["_y_true"] for r in results])
    preds = np.concatenate([r["_preds"] for r in results])
    naive = np.concatenate([r["_naive"] for r in results])
    single = np.concatenate([r["_single_preds"] for r in results])
    proba_all = np.concatenate([r["_proba"] for r in results])
    minutes_all = np.concatenate([r["_val_rows"]["minutes"].to_numpy(dtype=int) for r in results])
    played_mask = minutes_all > 0

    def _mae(a, b):
        return round(float(np.mean(np.abs(a - b))), 4)

    pooled = {
        "n": int(len(y_true)),
        "two_stage_mae": _mae(y_true, preds),
        "single_stage_mae": _mae(y_true, single),
        "naive_mae": _mae(y_true, naive),
        "two_stage_rmse": round(float(np.sqrt(np.mean((y_true - preds) ** 2))), 4),
        "single_stage_rmse": round(float(np.sqrt(np.mean((y_true - single) ** 2))), 4),
    }
    subgroups = {
        "played": {
            "n": int(played_mask.sum()),
            "two_stage_mae": _mae(y_true[played_mask], preds[played_mask]),
            "single_stage_mae": _mae(y_true[played_mask], single[played_mask]),
            "naive_mae": _mae(y_true[played_mask], naive[played_mask]),
        },
        "did_not_play": {
            "n": int((~played_mask).sum()),
            "two_stage_mae": _mae(y_true[~played_mask], preds[~played_mask]),
            "single_stage_mae": _mae(y_true[~played_mask], single[~played_mask]),
            "naive_mae": _mae(y_true[~played_mask], naive[~played_mask]),
        },
    }
    meets_rule = (
        pooled["two_stage_mae"] < SINGLE_STAGE_POOLED_MAE
        and subgroups["played"]["two_stage_mae"] <= SINGLE_STAGE_PLAYED_MAE + PLAYED_TOLERANCE
    )
    return {
        "season": "2026-27",
        "label": "walk_forward_two_stage",
        "gameweeks": [walkforward.public_gw_row(r) for r in results],
        "pooled": pooled,
        "subgroups": subgroups,
        "calibration_deciles": calibration_by_decile(played_mask.astype(float), proba_all),
        "decision_rule": {
            "rule": "ship candidate only if pooled two-stage MAE < 1.1685 AND played MAE <= 1.9756 + 0.05",
            "meets_rule": bool(meets_rule),
        },
        "honesty_rules": [
            "Two-stage walk-forward uses identical GW1-16 folds/observations as the single-stage W1 evaluation and TrialGate export.",
            "Walk-forward backtest numbers; never labelled or mixed with live pre-deadline snapshot results.",
        ],
        "_results": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gw", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = run_two_stage_walkforward(max_gw=args.max_gw)
    for row in payload["gameweeks"]:
        print(f"GW{row['gw']}: n={row['n']} two_stage_mae={row['model_mae']} single_mae={row['single_mae']} naive_mae={row['naive_mae']}")
    print("pooled:", payload["pooled"])
    print("subgroups:", payload["subgroups"])
    print("decision:", payload["decision_rule"])
    if args.out:
        public = {k: v for k, v in payload.items() if not k.startswith("_")}
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(public, f, indent=2, sort_keys=True)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
