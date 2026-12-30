"""Walk-forward evaluation of the xP model on the current season's GWs (Muse issue #16).

For each target gameweek ``k`` in 1..``max_gw`` the model is retrained on
everything known before GW ``k`` (all historical rows plus current-season rows
with GW < ``k``) and evaluated on the GW ``k`` rows of the current season.
This is a genuine expanding-window walk-forward: no GW ``k`` row is used to
train, and the GW ``k`` rows' feature values must not depend on any row with
GW >= ``k`` (leakage check, ``check_gw_leakage``).

The evaluation uses the same primitives as the production training path:
``train.load_training_data``, ``train.prepare_x``, ``train.train_single_stage``.
All numbers are reported as "walk-forward"; they are never labelled "live".

Run with:
    python src/model/walkforward.py [--max-gw 16] [--out PATH]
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
import live_predict  # noqa: E402
from features import build_feature_table  # noqa: E402

# Columns whose values must be identical for a GW k row whether the feature
# table is built with only rows GW <= k available or with all rows available.
COMPARE_COLUMNS = (
    list(train.FEATURE_COLUMNS)
    + [f"{c}_avg_last_{w}" for c in ("total_points", "minutes", "bps", "ict_index")
       for w in (3, 5)]
    + ["started_last_gw", "minutes_last_gw", "career_gw_count", "season_gw_count",
       "fixture_difficulty", "new_player_baseline"]
)


def _default_base_dir() -> str:
    return os.path.abspath(os.path.join(_HERE, "..", ".."))


def apply_real_fixture_difficulty(frame: pd.DataFrame, fixtures_df: pd.DataFrame) -> None:
    """Fill ``fixture_difficulty`` for the live season from each row's own
    fixture in the live fixtures file (home rating if was_home, away rating
    otherwise). The feature builder's fallback for seasons outside
    FIXTURES_AVAILABLE_SEASONS is a whole-season quantile proxy, which would
    make future gameweeks leak into past rows' difficulty values."""
    fx = fixtures_df[["id", "team_h_difficulty", "team_a_difficulty"]].dropna()
    fx = fx.set_index("id")

    def _difficulty(row):
        if pd.isna(row.get("fixture")) or row["fixture"] not in fx.index:
            return np.nan
        f = fx.loc[row["fixture"]]
        return f["team_h_difficulty"] if row["was_home"] else f["team_a_difficulty"]

    frame["fixture_difficulty"] = frame.apply(_difficulty, axis=1)


def load_inputs(base_dir: str = None):
    """Load the historical training rows, the current season's raw ledger
    rows, the featured current-season rows, and the live fixtures frame."""
    base_dir = base_dir or _default_base_dir()
    hist = train.load_training_data()  # excludes the live season (2026-27)
    bootstrap_path = os.path.join(base_dir, "data", "dashboard_bootstrap.json")
    with open(bootstrap_path, encoding="utf-8") as f:
        bootstrap = json.load(f)
    season = "2026-27"
    fx_path = os.path.join(base_dir, "data", "raw", season, "fixtures.csv")
    if not os.path.exists(fx_path):
        # data/raw/ is gitignored (it also holds personal entry history), so a
        # fresh clone / CI has no raw fixtures.csv. data/dashboard_fixtures.csv
        # is the committed stable copy of that same file (identical schema),
        # deliberately decoupled from data/raw/ for exactly this case -- see
        # .gitignore. Locally, when the raw file exists, it is still preferred
        # and behaviour/numbers are unchanged.
        fx_path = os.path.join(base_dir, "data", "dashboard_fixtures.csv")
    fixtures_df = pd.read_csv(fx_path)
    live_raw = live_predict.load_ledger_frame(season, bootstrap, fixtures_df)
    if live_raw is None or live_raw.empty:
        raise RuntimeError(f"no ledger rows found for season {season}")
    live_feat = build_feature_table(live_raw)
    apply_real_fixture_difficulty(live_feat, fixtures_df)
    return hist, live_raw, live_feat, fixtures_df


def naive_baseline_for(val_rows: pd.DataFrame) -> pd.Series:
    """The naive baseline: the player's own rolling-5 average before this GW."""
    return val_rows["total_points_avg_last_5"].fillna(0).clip(lower=0)


def _mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate_gw(hist: pd.DataFrame, live_feat: pd.DataFrame, k: int) -> dict:
    """Retrain on everything known before GW ``k``; evaluate on GW ``k`` rows.

    Returns the per-GW metrics plus the row-level arrays needed for pooling.
    """
    val_rows = live_feat[live_feat["GW"] == k]
    if val_rows.empty:
        raise ValueError(f"no rows for GW {k}")
    past_rows = live_feat[live_feat["GW"] < k]
    train_rows = pd.concat([hist, past_rows], ignore_index=True)
    X_train = train.prepare_x(train_rows)
    y_train = train_rows[train.TARGET_COLUMN].astype(float)
    model = train.train_single_stage(X_train, y_train)
    X_val = train.prepare_x(val_rows)
    preds = np.clip(model.predict(X_val), 0, None)
    y_true = val_rows[train.TARGET_COLUMN].to_numpy(dtype=float)
    naive = naive_baseline_for(val_rows).to_numpy(dtype=float)
    n = int(len(val_rows))
    return {
        "gw": int(k),
        "n": n,
        "model_mae": round(_mae(y_true, preds), 4),
        "naive_mae": round(_mae(y_true, naive), 4),
        "model_rmse": round(_rmse(y_true, preds), 4),
        "naive_rmse": round(_rmse(y_true, naive), 4),
        "_preds": preds,
        "_y_true": y_true,
        "_naive": naive,
    }


def check_gw_leakage(live_raw: pd.DataFrame, live_feat: pd.DataFrame,
                     k: int, fixtures_df: pd.DataFrame = None) -> bool:
    """Check that GW k rows' feature values are unchanged when the feature
    table is rebuilt with only rows GW <= k available (i.e. no row with
    GW > k influences a GW k row's features)."""
    raw_k = live_raw[live_raw["GW"] <= k]
    feat_k = build_feature_table(raw_k)
    if fixtures_df is not None:
        apply_real_fixture_difficulty(feat_k, fixtures_df)
    val_k = feat_k[feat_k["GW"] == k].sort_values("player_id").reset_index(drop=True)
    val_k = val_k[COMPARE_COLUMNS]
    val_full = live_feat[live_feat["GW"] == k].sort_values("player_id").reset_index(drop=True)
    val_full = val_full[COMPARE_COLUMNS]
    if len(val_k) != len(val_full):
        return False
    for col in COMPARE_COLUMNS:
        a = list(val_k[col])
        b = list(val_full[col])
        for x, y in zip(a, b):
            if pd.isna(x) and pd.isna(y):
                continue
            if x != y:
                return False
    return True


def public_gw_row(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def run_walkforward(base_dir: str = None, max_gw: int = 16,
                    out_path: str = None) -> dict:
    """Run the walk-forward for GWs 1..max_gw and write the report."""
    hist, live_raw, live_feat, fixtures_df = load_inputs(base_dir)
    results = []
    leakage = []
    for k in range(1, max_gw + 1):
        val_rows = live_feat[live_feat["GW"] == k]
        if val_rows.empty:
            continue
        result = evaluate_gw(hist, live_feat, k)
        results.append(result)
        ok = check_gw_leakage(live_raw, live_feat, k, fixtures_df)
        leakage.append({"gw": int(k), "ok": bool(ok)})

    # Pooled row-level metrics across all evaluated GWs.
    if results:
        y_true = np.concatenate([r["_y_true"] for r in results])
        model = np.concatenate([r["_preds"] for r in results])
        naive = np.concatenate([r["_naive"] for r in results])
        pooled = {
            "n": int(len(y_true)),
            "model_mae": round(_mae(y_true, model), 4),
            "naive_mae": round(_mae(y_true, naive), 4),
            "model_rmse": round(_rmse(y_true, model), 4),
            "naive_rmse": round(_rmse(y_true, naive), 4),
        }
    else:
        pooled = None

    payload = {
        "season": "2026-27",
        "label": "walk_forward",
        "generated_at": None,
        "honesty_rules": [
            "Walk-forward models are retrained per target gameweek on data known before that gameweek; no gameweek row is used to train.",
            "A GW k row's feature values are computed without any row with GW >= k (leakage check).",
            "Walk-forward numbers are evaluation results, never live pre-deadline snapshot numbers.",
        ],
        "gameweeks": [public_gw_row(r) for r in results],
        "pooled": pooled,
        "leakage_checks": leakage,
    }
    if out_path is None:
        base_dir = base_dir or _default_base_dir()
        out_path = os.path.join(base_dir, "data", "scorecard", "walkforward_2026-27.json")
    changed = write_report(payload, out_path)
    payload["generated_at"] = datetime_utc()
    if changed:
        write_report(payload, out_path)
    return payload


def datetime_utc() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_report(payload: dict, path: str) -> bool:
    import json as _json
    import os as _os
    old = None
    if _os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
    text = _json.dumps(payload, indent=2, sort_keys=True)
    if old == text:
        return False
    _os.makedirs(_os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gw", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = run_walkforward(max_gw=args.max_gw, out_path=args.out)
    for row in payload["gameweeks"]:
        print(f"GW{row['gw']}: n={row['n']} model_mae={row['model_mae']} naive_mae={row['naive_mae']}")
    print("pooled:", payload["pooled"])
    print("leakage ok:", all(c["ok"] for c in payload["leakage_checks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
