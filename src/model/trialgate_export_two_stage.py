"""TrialGate-format export for the two-stage model (Muse issue #20).

Same format and anonymisation as ``trialgate_export.py`` (single-stage),
but ``prediction`` is the two-stage walk-forward prediction
(P(plays) x E[points|plays]) on the identical GW1-16 observations.
Written to ``trialgate_export_two_stage.csv`` alongside the original
single-stage export, which is left untouched so TrialGate's reproduction
of the original model remains verifiable.

Run with:
    python src/model/trialgate_export_two_stage.py [--max-gw 16] [--out PATH]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import walkforward_two_stage  # noqa: E402
from trialgate_export import EXPORT_COLUMNS, anonymize_player_id  # noqa: E402


def build_export(base_dir: str = None, max_gw: int = 16) -> pd.DataFrame:
    payload = walkforward_two_stage.run_two_stage_walkforward(base_dir=base_dir, max_gw=max_gw)
    frames = []
    for result in payload["_results"]:
        val_rows = result["_val_rows"]
        minutes = val_rows["minutes"].to_numpy(dtype=int)
        frames.append(
            pd.DataFrame(
                {
                    "player_id": [anonymize_player_id(pid) for pid in val_rows["player_id"]],
                    "gameweek": int(result["gw"]),
                    "prediction": np.round(np.asarray(result["_preds"], dtype=float), 4),
                    "actual": np.asarray(result["_y_true"], dtype=float).astype(int),
                    "baseline": np.round(np.asarray(result["_naive"], dtype=float), 4),
                    "minutes": minutes,
                    "played": (minutes > 0).astype(int),
                }
            )
        )
    export = pd.concat(frames, ignore_index=True)
    export = export[EXPORT_COLUMNS].sort_values(["gameweek", "player_id"]).reset_index(drop=True)
    if export[EXPORT_COLUMNS].isna().any().any():
        raise RuntimeError("export contains NaN values; refusing to write silently-cleaned data")
    return export


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gw", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    base_dir = walkforward_two_stage.walkforward._default_base_dir()
    out_path = args.out or os.path.join(base_dir, "data", "exports", "trialgate", "trialgate_export_two_stage.csv")
    export = build_export(base_dir=base_dir, max_gw=args.max_gw)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    export.to_csv(out_path, index=False)
    model_mae = float(np.mean(np.abs(export["actual"] - export["prediction"])))
    naive_mae = float(np.mean(np.abs(export["actual"] - export["baseline"])))
    played = export["played"] == 1
    print(f"wrote {len(export)} rows to {out_path}")
    print(f"pooled model_mae={model_mae:.4f} naive_mae={naive_mae:.4f} n={len(export)}")
    print(
        "played MAE "
        f"{float(np.mean(np.abs(export.loc[played, 'actual'] - export.loc[played, 'prediction']))):.4f} "
        f"vs naive {float(np.mean(np.abs(export.loc[played, 'actual'] - export.loc[played, 'baseline']))):.4f} (n={int(played.sum())})"
    )
    print(
        "dnp MAE "
        f"{float(np.mean(np.abs(export.loc[~played, 'actual'] - export.loc[~played, 'prediction']))):.4f} "
        f"vs naive {float(np.mean(np.abs(export.loc[~played, 'actual'] - export.loc[~played, 'baseline']))):.4f} (n={int((~played).sum())})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
