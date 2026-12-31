"""Data contracts for collector ingest (Muse issue #23).

Schema validation at the point the collector writes its core files
(``fixtures.csv`` and ``gw_history.csv``): required columns, types, ranges
and per-column null rates. Contract failures raise ``ContractError`` with
counts, so the collector fails loudly in its log/CI instead of silently
persisting corrupt rows that later training reads as zeros.

Missing-vs-zero guard: missing values (``None``/``""``) are counted and
reported as missing -- validation never coerces them to 0, and required
columns (ids, round) must have zero missing. Optional columns may be
missing but their null rate is reported; a rate above the warning
threshold is surfaced in warnings so upstream missingness (the TrialGate
external evaluation's open limitation) stays visible.

Deliberately dependency-free (no pandera): the collector runs in a minimal
environment, and these checks are small pure functions over row dicts.
"""

from __future__ import annotations

MISSING = (None, "")

# column -> (min, max) inclusive numeric ranges; None bound = unbounded side.
FIXTURE_RANGES = {
    "id": (1, None),
    "event": (1, 38),
    "team_h": (1, 20),
    "team_a": (1, 20),
    "team_h_score": (None, None),
    "team_a_score": (None, None),
    "team_h_difficulty": (1, 5),
    "team_a_difficulty": (1, 5),
}
FIXTURE_REQUIRED = ["id", "event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"]

GW_HISTORY_RANGES = {
    "round": (1, 38),
    "minutes": (0, 120),
    "total_points": (-10, 50),
    "bps": (-50, 300),  # bps legitimately goes negative (e.g. -23 observed 2026-27)
    "goals_scored": (0, 10),
    "assists": (0, 10),
    "clean_sheets": (0, 3),
    "bonus": (0, 3),
    "value": (0, 200),
}
GW_HISTORY_REQUIRED = ["player_id", "round", "minutes", "total_points", "element_type"]

# Optional numeric columns where a high null rate is a warning, not a failure.
WARN_NULL_RATE = 0.5


class ContractError(ValueError):
    """Raised when ingested rows violate a collector data contract."""


def _is_missing(value) -> bool:
    return value in MISSING


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_rows(rows: list[dict], *, required: list[str], ranges: dict, label: str) -> dict:
    """Validate raw row dicts. Returns a report; raises ContractError on failures.

    Report: {"label", "n_rows", "null_rates", "missing_counts", "warnings"}.
    Missing values are counted per column and never converted to zero here.
    """
    if not rows:
        raise ContractError(f"{label}: no rows to validate (empty ingest)")

    present = set()
    for row in rows:
        present.update(row.keys())
    missing_columns = [c for c in required if c not in present]
    if missing_columns:
        raise ContractError(f"{label}: missing required column(s) {missing_columns}")

    n = len(rows)
    missing_counts = {c: sum(1 for r in rows if _is_missing(r.get(c))) for c in present}
    null_rates = {c: round(cnt / n, 4) for c, cnt in missing_counts.items()}

    errors = []
    for col in required:
        if missing_counts.get(col, 0) > 0:
            errors.append(f"{col}: {missing_counts[col]} missing required value(s) (must stay missing, never 0)")

    out_of_range: dict[str, int] = {}
    non_numeric: dict[str, int] = {}
    for col, (lo, hi) in ranges.items():
        if col not in present:
            continue
        for row in rows:
            raw = row.get(col)
            if _is_missing(raw):
                continue
            val = _as_float(raw)
            if val is None:
                non_numeric[col] = non_numeric.get(col, 0) + 1
                continue
            if (lo is not None and val < lo) or (hi is not None and val > hi):
                out_of_range[col] = out_of_range.get(col, 0) + 1
    for col, cnt in sorted(non_numeric.items()):
        errors.append(f"{col}: {cnt} non-numeric value(s)")
    for col, cnt in sorted(out_of_range.items()):
        lo, hi = ranges[col]
        errors.append(f"{col}: {cnt} value(s) outside allowed range [{lo}, {hi}]")

    warnings = []
    for col, rate in sorted(null_rates.items()):
        if col not in required and rate > WARN_NULL_RATE:
            warnings.append(f"{col}: null rate {rate:.1%} exceeds {WARN_NULL_RATE:.0%} warning threshold")

    if errors:
        raise ContractError(f"{label} contract failure ({n} rows): " + "; ".join(errors))

    return {
        "label": label,
        "n_rows": n,
        "null_rates": null_rates,
        "missing_counts": missing_counts,
        "warnings": warnings,
    }


def validate_fixtures(rows: list[dict]) -> dict:
    return validate_rows(rows, required=FIXTURE_REQUIRED, ranges=FIXTURE_RANGES, label="fixtures")


def validate_gw_history(rows: list[dict]) -> dict:
    return validate_rows(rows, required=GW_HISTORY_REQUIRED, ranges=GW_HISTORY_RANGES, label="gw_history")
