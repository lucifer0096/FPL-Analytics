"""Public model scorecard: immutable pre-deadline snapshots scored per gameweek.

Honesty contract (also copied into every generated scorecard JSON so the
dashboard and README can quote it verbatim):

1. Live numbers come ONLY from prediction snapshots captured before that
   gameweek's deadline. Snapshot files are write-once: a second capture for the
   same (season, gameweek) never overwrites the first, and capture refuses to
   run once the deadline has passed. No predictions are ever retro-fitted.
2. Backtest numbers come from the chronological validation split in
   ``models/metrics.json`` (2025-26 was never used to train the model) and are
   stored in a separate ``backtest`` block, never mixed with live results.
3. MAE is computed over every matched player-gameweek row in the sample; the
   sample size (n) is reported alongside every MAE.
4. Rolling MAE pools the most recent 5 scored gameweeks; season-to-date pools
   every scored gameweek this season. Both are pooled row-level MAEs, not an
   average of per-gameweek MAEs.
5. FPL's own ``ep_next`` baseline is recorded exactly as FPL published it when
   the snapshot was captured. For historical seasons the upstream data source
   warns its scraped xP field may carry post-match information; that caveat is
   repeated on the backtest block too.

This module is deliberately Streamlit-free so the collector workflow and the
dashboard share the same calculation.
"""

from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCORECARD_DIR = os.path.join(PROJECT_DIR, "data", "scorecard")
SNAPSHOTS_DIR = os.path.join(SCORECARD_DIR, "snapshots")
SCORECARD_PATH = os.path.join(SCORECARD_DIR, "scorecard.json")
METRICS_PATH = os.path.join(PROJECT_DIR, "models", "metrics.json")

HONESTY_RULES = [
    "Live predictions are captured before the gameweek deadline and are never overwritten or retro-fitted.",
    "Backtest numbers come from the 2025-26 chronological validation split and are labelled separately from live results.",
    "MAE is over all matched player-gameweek rows; sample size is shown for every figure.",
    "Rolling MAE pools the most recent 5 scored gameweeks; season-to-date pools every scored gameweek (row-level MAE, not an average of weekly MAEs).",
    "FPL's own ep_next/xP baseline is recorded as published at snapshot time; the historical source warns its scraped xP may include post-match information, so the backtest comparison carries that caveat.",
]


def _parse_iso(value) -> datetime | None:
    if value is None:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


def snapshot_path(season: str, gw: int, snapshots_dir: str = None) -> str:
    base = snapshots_dir or SNAPSHOTS_DIR
    return os.path.join(base, season, f"gw{int(gw)}_pre_deadline.json")


def load_snapshot(season: str, gw: int, snapshots_dir: str = None) -> dict | None:
    path = snapshot_path(season, gw, snapshots_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def capture_pre_deadline_snapshot(
    season: str,
    gw: int,
    deadline_time: str,
    predictions,
    captured_at: str | None = None,
    snapshots_dir: str = None,
    model_version: str = "single_stage",
) -> tuple[bool, str]:
    """Persist a write-once pre-deadline prediction snapshot.

    Returns ``(written, path_or_reason)``. If a snapshot already exists for
    ``(season, gw)`` it is left untouched (immutability). If ``captured_at``
    is at/after the deadline the capture is refused -- this is the guard that
    makes retro-fitting structurally impossible, not just a policy note.
    """
    path = snapshot_path(season, gw, snapshots_dir)
    if os.path.exists(path):
        return False, path
    deadline = _parse_iso(deadline_time)
    captured = _parse_iso(captured_at) if captured_at else datetime.now(timezone.utc)
    if deadline is None:
        return False, "missing or unparseable deadline_time -- refusing to snapshot"
    if captured is None:
        return False, "unparseable captured_at timestamp -- refusing to snapshot"
    if captured >= deadline:
        return False, f"captured_at {captured.isoformat()} is at/after deadline {deadline.isoformat()}"

    if hasattr(predictions, "to_dict"):
        records = predictions.to_dict(orient="records")
    else:
        records = list(predictions)
    clean_records = []
    for rec in records:
        def _num(key):
            value = rec.get(key)
            if value is None:
                return None
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return None if math.isnan(value) else round(value, 6)

        clean_records.append({
            "player_id": int(rec["player_id"]),
            "name": rec.get("name"),
            "position": rec.get("position"),
            "team": rec.get("team"),
            "predicted_points": _num("predicted_points"),
            "naive_baseline": _num("naive_baseline"),
            "fpl_ep_next": _num("fpl_ep_next"),
        })

    payload = {
        "season": season,
        "gw": int(gw),
        "deadline_time": deadline_time,
        "captured_at": captured.isoformat().replace("+00:00", "Z"),
        "model_version": model_version,
        "label": "live_pre_deadline",
        "notes": "Captured before the gameweek deadline; write-once and never retro-fitted.",
        "predictions": clean_records,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return True, path


def list_snapshots(season: str, snapshots_dir: str = None) -> list[dict]:
    base = snapshots_dir or SNAPSHOTS_DIR
    season_dir = os.path.join(base, season)
    if not os.path.isdir(season_dir):
        return []
    out = []
    for fname in sorted(os.listdir(season_dir)):
        if not (fname.startswith("gw") and fname.endswith(".json")):
            continue
        with open(os.path.join(season_dir, fname), encoding="utf-8") as f:
            out.append(json.load(f))
    out.sort(key=lambda snap: int(snap.get("gw", 0)))
    return out


def load_actuals_from_ledger(ledger_path: str, season: str) -> dict[int, dict[int, float]]:
    """Return ``{gw: {player_id: total_points}}`` from the committed per-GW
    ledger (or raw collector gw_history.csv, which uses the same ``round`` and
    ``player_id`` columns). Duplicate rows for a double gameweek are summed."""
    if not ledger_path or not os.path.exists(ledger_path):
        return {}
    actuals: dict[int, dict[int, float]] = {}
    with open(ledger_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gw_raw = row.get("round", row.get("GW"))
            pid_raw = row.get("player_id", row.get("element"))
            pts_raw = row.get("total_points")
            try:
                gw = int(float(gw_raw))
                pid = int(float(pid_raw))
                pts = float(pts_raw)
            except (TypeError, ValueError):
                continue
            if math.isnan(pts):
                continue
            bucket = actuals.setdefault(gw, {})
            bucket[pid] = bucket.get(pid, 0.0) + pts
    return actuals


def score_snapshot(snapshot: dict, actuals_by_player: dict[int, float]) -> dict | None:
    """Compare one immutable snapshot with that gameweek's real outcomes.
    Returns None if there are zero matched rows (e.g. not played yet)."""
    if not actuals_by_player:
        return None
    model_abs = []
    naive_abs = []
    fpl_abs = []
    pairs = []  # (predicted, actual) for live calibration (#22); internal only
    for pred in snapshot.get("predictions", []):
        pid = int(pred["player_id"])
        if pid not in actuals_by_player:
            continue
        actual = float(actuals_by_player[pid])
        if pred.get("predicted_points") is not None:
            model_abs.append(abs(float(pred["predicted_points"]) - actual))
            pairs.append((float(pred["predicted_points"]), actual))
        if pred.get("naive_baseline") is not None:
            naive_abs.append(abs(float(pred["naive_baseline"]) - actual))
        if pred.get("fpl_ep_next") is not None:
            fpl_abs.append(abs(float(pred["fpl_ep_next"]) - actual))
    if not model_abs:
        return None

    def _mae(values):
        return round(sum(values) / len(values), 4) if values else None

    return {
        "gw": int(snapshot["gw"]),
        "label": "live",
        "captured_at": snapshot.get("captured_at"),
        "deadline_time": snapshot.get("deadline_time"),
        "n": len(model_abs),
        "model_mae": _mae(model_abs),
        "naive_mae": _mae(naive_abs),
        "naive_n": len(naive_abs),
        "fpl_xp_mae": _mae(fpl_abs),
        "fpl_xp_n": len(fpl_abs),
        "_pairs": pairs,
        "_model_abs_sum": sum(model_abs),
        "_naive_abs_sum": sum(naive_abs),
        "_fpl_abs_sum": sum(fpl_abs),
    }


def _aggregate(rows: list[dict]) -> dict:
    """Pooled row-level MAE across the supplied scored gameweeks."""
    model_n = sum(r["n"] for r in rows)
    model_sum = sum(r["_model_abs_sum"] for r in rows)
    naive_n = sum(r.get("naive_n", 0) for r in rows)
    naive_sum = sum(r.get("_naive_abs_sum", 0.0) for r in rows)
    fpl_n = sum(r.get("fpl_xp_n", 0) for r in rows)
    fpl_sum = sum(r.get("_fpl_abs_sum", 0.0) for r in rows)
    return {
        "n": int(model_n),
        "model_mae": round(model_sum / model_n, 4) if model_n else None,
        "naive_mae": round(naive_sum / naive_n, 4) if naive_n else None,
        "naive_n": int(naive_n),
        "fpl_xp_mae": round(fpl_sum / fpl_n, 4) if fpl_n else None,
        "fpl_xp_n": int(fpl_n),
    }


def load_backtest_block(metrics_path: str = None) -> dict:
    path = metrics_path or METRICS_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        metrics = json.load(f)
    single = metrics.get("single_stage", {})
    naive = metrics.get("naive_baseline", {})
    fpl = metrics.get("fpl_xp_baseline", {})
    return {
        "label": "backtest",
        "source": "models/metrics.json chronological validation split",
        "season": metrics.get("validation_season"),
        "n_rows": fpl.get("n_rows"),
        "model_mae": round(single["mae"], 4) if "mae" in single else None,
        "naive_mae": round(naive["mae"], 4) if "mae" in naive else None,
        "fpl_xp_mae": round(fpl["mae"], 4) if "mae" in fpl else None,
        "caveat": (
            "Backtest only (2025-26 was held out from training). Not a live result; "
            "the historical FPL xP source warns its scraped xP may include post-match "
            "information, so that baseline is informative rather than fully leak-free."
        ),
    }


# Drift thresholds (#22), documented here and copied into every scorecard
# payload so the dashboard/README quote the same numbers. Live alerts need
# at least MIN_SCORED_GWS_FOR_DRIFT scored gameweeks; below that the status
# is honestly "insufficient_live_data", never a false ok.
DRIFT_THRESHOLDS = {
    "min_scored_gws_for_alerts": 2,
    "rolling_model_must_beat_naive": True,
    "max_abs_mean_bias_points": 0.5,
}
_CALIBRATION_BANDS = [(0.0, 0.5, "0-0.5"), (0.5, 1.5, "0.5-1.5"), (1.5, 3.0, "1.5-3"), (3.0, float("inf"), "3+")]


def live_calibration(pairs: list) -> dict:
    """Pooled live calibration: mean predicted vs actual overall and by
    predicted-points band. Empty/insufficient data is reported as such."""
    if not pairs:
        return {"n": 0, "mean_predicted": None, "mean_actual": None, "mean_bias": None, "bins": []}
    preds = [p for p, _a in pairs]
    acts = [a for _p, a in pairs]
    bins = []
    for lo_b, hi_b, label in _CALIBRATION_BANDS:
        idx = [i for i, p in enumerate(preds) if lo_b <= p < hi_b]
        if idx:
            bins.append({
                "band": label,
                "n": len(idx),
                "mean_predicted": round(sum(preds[i] for i in idx) / len(idx), 4),
                "mean_actual": round(sum(acts[i] for i in idx) / len(idx), 4),
            })
    mean_pred = sum(preds) / len(preds)
    mean_act = sum(acts) / len(acts)
    return {
        "n": len(pairs),
        "mean_predicted": round(mean_pred, 4),
        "mean_actual": round(mean_act, 4),
        "mean_bias": round(mean_pred - mean_act, 4),
        "bins": bins,
    }


def live_drift(scored_rows: list, calibration: dict, rolling_summary: dict) -> dict:
    """Documented drift assessment over scored live gameweeks (#22)."""
    thresholds = dict(DRIFT_THRESHOLDS)
    alerts = []
    if len(scored_rows) < thresholds["min_scored_gws_for_alerts"]:
        return {"status": "insufficient_live_data", "alerts": alerts, "thresholds": thresholds}
    if (rolling_summary.get("model_mae") is not None and rolling_summary.get("naive_mae") is not None
            and rolling_summary["model_mae"] > rolling_summary["naive_mae"]):
        alerts.append(
            f"rolling model MAE {rolling_summary['model_mae']} worse than naive {rolling_summary['naive_mae']}"
        )
    bias = calibration.get("mean_bias")
    if bias is not None and abs(bias) > thresholds["max_abs_mean_bias_points"]:
        alerts.append(f"pooled live mean bias {bias} exceeds +/-{thresholds['max_abs_mean_bias_points']} points")
    return {
        "status": "alert" if alerts else "ok",
        "alerts": alerts,
        "thresholds": thresholds,
    }


def build_scorecard(
    season: str,
    snapshots: list[dict],
    actuals_by_gw: dict[int, dict[int, float]],
    backtest: dict = None,
    rolling_window: int = 5,
    generated_at: str = None,
) -> dict:
    scored = []
    pending = []
    for snap in sorted(snapshots, key=lambda s: int(s.get("gw", 0))):
        gw = int(snap["gw"])
        row = score_snapshot(snap, actuals_by_gw.get(gw, {}))
        if row is None:
            pending.append(gw)
        else:
            scored.append(row)

    public_rows = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in scored
    ]
    rolling_rows = scored[-rolling_window:] if scored else []
    season_summary = _aggregate(scored) if scored else _aggregate([])
    rolling_summary = _aggregate(rolling_rows) if rolling_rows else _aggregate([])
    if rolling_rows:
        rolling_summary["window"] = rolling_window
        rolling_summary["gws"] = [r["gw"] for r in rolling_rows]

    # Live calibration + drift (#22): pooled over scored snapshots only.
    all_pairs = [pair for row in scored for pair in row.get("_pairs", [])]
    calibration = live_calibration(all_pairs)
    drift = live_drift(scored, calibration, rolling_summary)

    # Missed snapshots (#28): a completed gameweek (present in the ledger
    # actuals) with NO immutable pre-deadline snapshot can never be scored
    # live -- snapshots are write-once and refuse capture after the deadline,
    # so the gap is permanent and must be surfaced, not silently skipped.
    # Gameweeks before the first snapshot are deliberately not backfilled
    # (the capture system did not exist yet), so they are not "missed".
    snapshot_gws = sorted({int(s.get("gw", 0)) for s in snapshots})
    missed = []
    if snapshot_gws:
        have = set(snapshot_gws)
        first = snapshot_gws[0]
        missed = [
            int(gw) for gw, acts in sorted((actuals_by_gw or {}).items())
            if acts and int(gw) >= first and int(gw) not in have
        ]

    return {
        "season": season,
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "honesty_rules": HONESTY_RULES,
        "backtest": backtest if backtest is not None else load_backtest_block(),
        "live": {
            "label": "live",
            "scored_gws": len(scored),
            "pending_snapshot_gws": pending,
            "missed_snapshot_gws": missed,
            "per_gameweek": public_rows,
            "season_to_date": season_summary,
            "rolling": rolling_summary,
            "calibration": calibration,
            "drift": drift,
            "rolling_window": rolling_window,
            "note": (
                "Live rows exist only for gameweeks with an immutable pre-deadline snapshot "
                "and a completed ledger result."
                if not scored else
                "Live rows come only from immutable pre-deadline snapshots."
            ),
        },
    }


def write_scorecard_if_changed(payload: dict, path: str = None) -> bool:
    path = path or SCORECARD_PATH
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old_text = f.read()
        try:
            # Ignore the top-level generated_at stamp: it changes on every
            # build, so comparing it would rewrite (and, in the collector
            # workflow, recommit) scorecard.json every run even when no
            # score actually changed (#28).
            old_cmp = {k: v for k, v in json.loads(old_text).items() if k != "generated_at"}
            new_cmp = {k: v for k, v in payload.items() if k != "generated_at"}
            if old_cmp == new_cmp:
                return False
        except json.JSONDecodeError:
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return True


def load_walkforward_block(season: str, out_path: str = None) -> dict | None:
    """Load the walk-forward evaluation report for ``season``
    (``data/scorecard/walkforward_{season}.json``), if present.

    The walk-forward is an evaluation of the model on the current season's
    completed gameweeks; it is reported separately from the live
    pre-deadline snapshot track record."""
    path = out_path or os.path.join(SCORECARD_DIR, f"walkforward_{season}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_error_decomposition_block(season: str, out_path: str = None) -> dict | None:
    """Load the walk-forward subgroup error decomposition for ``season``
    (``data/scorecard/error_decomposition_{season}.json``), if present.
    Generated by ``src/model/error_decomposition.py`` (issue #25); reported
    separately from live scoring, exactly like the walk-forward block."""
    path = out_path or os.path.join(SCORECARD_DIR, f"error_decomposition_{season}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_conformal_block(season: str, out_path: str = None) -> dict | None:
    """Load walk-forward conformal calibration for ``season`` (#21), if present.
    Generated by ``src/model/conformal.py`` from walk-forward residuals;
    labelled walk_forward_calibration, never mixed with live scoring."""
    path = out_path or os.path.join(SCORECARD_DIR, f"conformal_{season}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_scorecard_for_season(
    season: str,
    snapshots_dir: str = None,
    ledger_path: str = None,
    metrics_path: str = None,
    out_path: str = None,
    generated_at: str = None,
) -> tuple[dict, bool]:
    snapshots = list_snapshots(season, snapshots_dir)
    actuals = load_actuals_from_ledger(
        ledger_path or os.path.join(PROJECT_DIR, "data", "gw_ledger", f"{season}.csv"),
        season,
    )
    payload = build_scorecard(
        season, snapshots, actuals, load_backtest_block(metrics_path),
        generated_at=generated_at,
    )
    walkforward = load_walkforward_block(season)
    if walkforward is not None:
        payload["walk_forward"] = walkforward
    decomposition = load_error_decomposition_block(season)
    if decomposition is not None:
        payload["error_decomposition"] = decomposition
    conformal = load_conformal_block(season)
    if conformal is not None:
        payload["conformal"] = conformal
    changed = write_scorecard_if_changed(payload, out_path or SCORECARD_PATH)
    return payload, changed
