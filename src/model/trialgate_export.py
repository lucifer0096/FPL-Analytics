"""Generate the TrialGate-confidence row-level walk-forward export (#19).

Re-runs the existing expanding-window walk-forward for GW1-16 of 2026-27
using ``walkforward.evaluate_gw`` unchanged (same retraining, same leakage
rules, same naive baseline), and writes one row per player-gameweek with:

    player_id, gameweek, prediction, actual, baseline, minutes, played

``player_id`` values are a stable SHA-256 hash (first 16 hex chars) of the
numeric FPL id -- the same player keeps the same hash across gameweeks so
rows can be linked, but no real FPL id, name or web_name is exported.
``played`` is 1 when minutes > 0 else 0; DNP rows (minutes = 0) are included,
exactly as in the committed pooled metrics.

This is a historical walk-forward backtest export, NOT live predictions.
Live pre-deadline snapshots start at GW18 and are kept separate.

Run with:
    python src/model/trialgate_export.py [--max-gw 16] [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import walkforward  # noqa: E402

EXPORT_COLUMNS = ["player_id", "gameweek", "prediction", "actual", "baseline", "minutes", "played"]


def anonymize_player_id(player_id) -> str:
    """Stable anonymized hash for a numeric FPL player id (16 hex chars)."""
    digest = hashlib.sha256(f"fpl-player-{int(player_id)}".encode()).hexdigest()
    return digest[:16]


def build_export(base_dir: str = None, max_gw: int = 16) -> pd.DataFrame:
    """Run the walk-forward GW1..max_gw and return the row-level export frame."""
    hist, _live_raw, live_feat, _fixtures_df = walkforward.load_inputs(base_dir)
    frames = []
    for k in range(1, max_gw + 1):
        val_rows = live_feat[live_feat["GW"] == k]
        if val_rows.empty:
            continue
        result = walkforward.evaluate_gw(hist, live_feat, k)
        preds = np.asarray(result["_preds"], dtype=float)
        y_true = np.asarray(result["_y_true"], dtype=float)
        naive = np.asarray(result["_naive"], dtype=float)
        if not (len(val_rows) == len(preds) == len(y_true) == len(naive)):
            raise RuntimeError(f"GW{k}: row alignment mismatch between features and predictions")
        minutes = val_rows["minutes"].to_numpy(dtype=int)
        frames.append(
            pd.DataFrame(
                {
                    "player_id": [anonymize_player_id(pid) for pid in val_rows["player_id"]],
                    "gameweek": int(k),
                    "prediction": np.round(preds, 4),
                    "actual": y_true.astype(int),
                    "baseline": np.round(naive, 4),
                    "minutes": minutes,
                    "played": (minutes > 0).astype(int),
                }
            )
        )
    if not frames:
        raise RuntimeError("no walk-forward rows generated")
    export = pd.concat(frames, ignore_index=True)
    export = export[EXPORT_COLUMNS].sort_values(["gameweek", "player_id"]).reset_index(drop=True)
    if export[EXPORT_COLUMNS].isna().any().any():
        raise RuntimeError("export contains NaN values; refusing to write silently-cleaned data")
    return export


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gw", type=int, default=16)
    parser.add_argument("--out", default=None, help="output CSV path (default: data/exports/trialgate/trialgate_export.csv)")
    args = parser.parse_args(argv)
    base_dir = walkforward._default_base_dir()
    out_path = args.out or os.path.join(base_dir, "data", "exports", "trialgate", "trialgate_export.csv")
    export = build_export(base_dir=base_dir, max_gw=args.max_gw)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    export.to_csv(out_path, index=False)
    model_mae = float(np.mean(np.abs(export["actual"] - export["prediction"])))
    naive_mae = float(np.mean(np.abs(export["actual"] - export["baseline"])))
    print(f"wrote {len(export)} rows to {out_path}")
    print(f"pooled model_mae={model_mae:.4f} naive_mae={naive_mae:.4f} n={len(export)}")
    for gw, grp in export.groupby("gameweek"):
        print(
            f"GW{int(gw)}: n={len(grp)} "
            f"model_mae={np.mean(np.abs(grp['actual'] - grp['prediction'])):.4f} "
            f"naive_mae={np.mean(np.abs(grp['actual'] - grp['baseline'])):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
