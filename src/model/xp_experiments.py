"""xP model experiments (Muse issue #17).

Runs a set of leak-free feature/model variants on the standard chronological
split (train on seasons before 2025-26, validate on 2025-26) and reports each
variant's MAE (overall and played-only), a seed-ensemble blend of the
single-stage and two-stage models, an error decomposition (by position,
minutes bucket, price band), and the experiments that are data-blocked.

Run with:
    python src/model/xp_experiments.py [--out PATH]
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train  # noqa: E402
import features as ffeatures  # noqa: E402

# Experiments that cannot be evaluated with the committed data:
DATA_BLOCKED = [
    {
        "id": "xG_xA_features",
        "reason": "xG/xA are only present from 2022-23 onward in the feature table; earlier seasons are NaN, so a full-history model cannot use them without imputation.",
    },
    {
        "id": "set_piece_taker_flags",
        "reason": "No source in the committed data provides set-piece taker flags.",
    },
    {
        "id": "elo_features",
        "reason": "Team Elo is not derivable from the committed fixtures/rows.",
    },
]


def _default_base_dir() -> str:
    return os.path.abspath(os.path.join(_HERE, "..", ".."))


def build_X(df: pd.DataFrame, extra_cols=None) -> pd.DataFrame:
    """Feature matrix: the allowlisted FEATURE_COLUMNS plus optional extra
    columns (integer codes / label codes, not new categorical features)."""
    cols = list(train.FEATURE_COLUMNS)
    if extra_cols:
        cols = cols + [c for c in extra_cols if c in df.columns]
    X = df[cols].copy()
    for col in train.CATEGORICAL_FEATURES:
        X[col] = X[col].astype("category")
    return X


def minutes_bucket_codes(df: pd.DataFrame) -> pd.Series:
    """Bucket of the lagged minutes (minutes_last_gw), not the row's own
    minutes: a row's own minutes is that gameweek's outcome, so using it as
    a feature would leak the target."""
    if "minutes_last_gw" in df.columns:
        m = df["minutes_last_gw"]
    else:
        m = df["minutes"]
    codes = pd.Series(np.nan, index=df.index)
    codes[m == 0] = 0
    codes[(m > 0) & (m < 60)] = 1
    codes[m >= 60] = 2
    return codes


def price_band_codes(df: pd.DataFrame) -> pd.Series:
    """Map value/10 onto the shared price-band labels (code = label index)."""
    s = pd.cut(df["value"] / 10.0, bins=ffeatures.PRICE_BAND_EDGES, labels=ffeatures.PRICE_BAND_LABELS)
    mapping = {label: i for i, label in enumerate(ffeatures.PRICE_BAND_LABELS)}
    return s.map(mapping)


def recency_weighted_avg_last(df: pd.DataFrame, window: int = 5, decay: float = 0.5) -> pd.Series:
    """Per-row recency-weighted average of the player's past total_points
    over the last `window` gameweeks (decay weights; the most recent past
    gameweek counts fully, older ones decay). Only uses each player's own
    lagged total_points."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("player_code", sort=False):
        g = g.sort_values(["season", "GW"], kind="stable")
        vals = g["total_points"].to_numpy(dtype=float)
        idx = g.index.to_numpy()
        for t in range(len(vals)):
            lo = max(0, t - window)
            past = vals[lo:t]
            if len(past) == 0:
                continue
            w = decay ** np.arange(len(past) - 1, -1, -1)
            out.iloc[idx[t]] = float(np.sum(past * w) / np.sum(w))
    return out


def naive_baseline(val_df: pd.DataFrame) -> np.ndarray:
    return val_df["total_points_avg_last_5"].fillna(0).clip(lower=0).to_numpy(dtype=float)


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def played_mask(val_df: pd.DataFrame) -> np.ndarray:
    return (val_df["played"] == 1).to_numpy()


def evaluate_variant(name, X_train, y_train, X_val, y_val, played, naive):
    model = train.train_single_stage(X_train, y_train)
    preds = np.clip(model.predict(X_val), 0, None)
    y_true = np.asarray(y_val, dtype=float)
    result = {
        "id": name,
        "n": int(len(y_true)),
        "model_mae": round(mae(y_true, preds), 4),
        "naive_mae": round(mae(y_true, naive), 4),
    }
    pm = played
    if pm.sum() > 0:
        result["played_model_mae"] = round(mae(y_true[pm], preds[pm]), 4)
        result["played_naive_mae"] = round(mae(y_true[pm], naive[pm]), 4)
    else:
        result["played_model_mae"] = None
        result["played_naive_mae"] = None
    return result


def run_experiments(base_dir: str = None) -> dict:
    base_dir = base_dir or _default_base_dir()
    df = train.load_training_data()
    train_df, val_df = train.chronological_split(df)
    y_train = train_df[train.TARGET_COLUMN].astype(float)
    y_val = val_df[train.TARGET_COLUMN].to_numpy(dtype=float)
    naive = naive_baseline(val_df)
    played = played_mask(val_df)

    experiments = []

    # Baseline: the allowlisted feature set.
    X_train = train.prepare_x(train_df)
    X_val = train.prepare_x(val_df)
    experiments.append(evaluate_variant("baseline", X_train, y_train, X_val, y_val, played, naive))

    # Variant: minutes buckets (0 / 1-59 / 60+).
    X_val_mb = build_X(val_df, extra_cols=["minutes_bucket"]).copy()
    X_val_mb["minutes_bucket"] = minutes_bucket_codes(val_df)
    X_train_mb = build_X(train_df, extra_cols=["minutes_bucket"]).copy()
    X_train_mb["minutes_bucket"] = minutes_bucket_codes(train_df)
    experiments.append(evaluate_variant("minutes_bucket", X_train_mb, y_train, X_val_mb, y_val, played, naive))

    # Variant: market signals (price band from value).
    X_val_pb = build_X(val_df, extra_cols=["price_band"]).copy()
    X_val_pb["price_band"] = price_band_codes(val_df)
    X_train_pb = build_X(train_df, extra_cols=["price_band"]).copy()
    X_train_pb["price_band"] = price_band_codes(train_df)
    experiments.append(evaluate_variant("market_signals", X_train_pb, y_train, X_val_pb, y_val, played, naive))

    # Variant: recency weighting -- replace the equal-weight 5-game
    # total_points average with a decay-weighted one (same window).
    df_all = pd.concat([train_df, val_df])
    rec_avg = recency_weighted_avg_last(df_all, window=5, decay=0.5)
    X_train_rw = build_X(train_df, extra_cols=["total_points_avg_last_5_recency"])
    X_train_rw["total_points_avg_last_5_recency"] = rec_avg.reindex(train_df.index)
    X_val_rw = build_X(val_df, extra_cols=["total_points_avg_last_5_recency"])
    X_val_rw["total_points_avg_last_5_recency"] = rec_avg.reindex(val_df.index)
    experiments.append(evaluate_variant("recency_weighted", X_train_rw, y_train, X_val_rw, y_val, played, naive))

    # Seed ensembling: blend the single-stage model with the two-stage
    # (P(plays) x E[points|plays]) predictions. Weights over the two.
    X_val_base = X_val
    played_train = train_df[train.PLAYED_COLUMN]
    play_clf = train.train_play_classifier(X_train, played_train)
    proba = play_clf.predict_proba(X_val_base)[:, 1]
    played_mask_train = played_train == 1
    points_model = train.train_points_given_played(
        X_train[played_mask_train], y_train[played_mask_train]
    )
    points_given_played = np.clip(points_model.predict(X_val_base), 0, None)
    two_stage_pred = proba * points_given_played
    # single-stage predictions from the baseline model
    base_model = train.train_single_stage(X_train, y_train)
    single_pred = np.clip(base_model.predict(X_val_base), 0, None)
    for alpha in (1.0, 0.5, 0.0):
        blend = alpha * single_pred + (1 - alpha) * two_stage_pred
        result = {
            "id": f"ensemble_alpha_{alpha}",
            "n": int(len(y_val)),
            "model_mae": round(mae(y_val, blend), 4),
            "naive_mae": round(mae(y_val, naive), 4),
        }
        if played.sum() > 0:
            result["played_model_mae"] = round(mae(y_val[played], blend[played]), 4)
            result["played_naive_mae"] = round(mae(y_val[played], naive[played]), 4)
        else:
            result["played_model_mae"] = None
            result["played_naive_mae"] = None
        experiments.append(result)

    # Error decomposition of the baseline model on the validation rows.
    base_model = train.train_single_stage(X_train, y_train)
    base_preds = np.clip(base_model.predict(X_val_base), 0, None)
    decomposition = {
        "by_position": {},
        "by_minutes_bucket": {},
        "by_price_band": {},
    }
    for col, key in (("position", "by_position"),
                     ("minutes_bucket", "by_minutes_bucket"),
                     ("price_band", "by_price_band")):
        if col == "minutes_bucket":
            gkeys = (
                minutes_bucket_codes(val_df)
                .map({0: "0", 1: "1-59", 2: "60+"})
                .fillna("unknown")
                .astype(str)
            )
        elif col == "price_band":
            gkeys = pd.cut(
                val_df["value"] / 10.0,
                bins=ffeatures.PRICE_BAND_EDGES,
                labels=ffeatures.PRICE_BAND_LABELS,
            ).fillna("unknown").astype(str)
        else:
            gkeys = val_df["position"].astype(str)
        for gval in gkeys.unique():
            mask = (gkeys.to_numpy() == gval)
            sub_mae = round(mae(y_val[mask], base_preds[mask]), 4)
            sub_played = played[mask]
            if sub_played.sum() > 0:
                sub_played_mae = round(mae(y_val[mask][sub_played], base_preds[mask][sub_played]), 4)
            else:
                sub_played_mae = None
            decomposition[key][gval] = {
                "n": int(mask.sum()),
                "model_mae": sub_mae,
                "played_model_mae": sub_played_mae,
            }

    payload = {
        "season": "2025-26",
        "label": "xp_experiments",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "validation": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "val_played_rows": int(played.sum()),
        },
        "experiments": experiments,
        "error_decomposition": decomposition,
        "data_blocked": DATA_BLOCKED,
    }
    return payload


def write_payload(payload: dict, out_path: str) -> bool:
    import json as _json
    import os as _os
    text = _json.dumps(payload, indent=2, sort_keys=True)
    if _os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            if f.read() == text:
                return False
    _os.makedirs(_os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = run_experiments()
    out = args.out or os.path.join(_default_base_dir(), "data", "model", "xp_experiments.json")
    write_payload(payload, out)
    for exp in payload["experiments"]:
        print(f"{exp['id']}: n={exp['n']} mae={exp['model_mae']} naive={exp['naive_mae']}"
              + (f" played_mae={exp.get('played_model_mae')}" if exp.get("played_model_mae") is not None else ""))
    print("data_blocked:", [d["id"] for d in payload["data_blocked"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
