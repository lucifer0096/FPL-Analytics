"""Public model scorecard (#13).

Shows the live, pre-deadline track record (per-gameweek and rolling /
season-to-date MAE for the model vs naive baseline vs FPL's own xP) separately
from the 2025-26 chronological backtest in models/metrics.json. Live numbers
only ever come from immutable snapshots captured before a gameweek's deadline,
scored against the completed ledger — never retro-fitted."""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared import inject_shared_css, load_scorecard, render_sidebar

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(
    page_title="FPL Analytics — Model Scorecard",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_shared_css()
render_sidebar()

st.markdown("""
<div class="app-hero">
<h1>🧾 Public Model Scorecard</h1>
<p>An honest running track record: per-gameweek and rolling / season-to-date
mean absolute error (MAE) for this project's xP model against the naive
baseline and FPL's own xP. Live rows come only from immutable snapshots
captured before each gameweek's deadline; backtest numbers are labelled
separately and never mixed with live results.</p>
</div>
""", unsafe_allow_html=True)

card = load_scorecard()
if not card:
    st.info(
        "No scorecard data available yet. Run src/collector/refresh_dashboard_fallbacks.py "
        "or the scheduled collector workflow to generate data/scorecard/scorecard.json."
    )
else:
    backtest = card.get("backtest") or {}
    live = card.get("live") or {}
    season = card.get("season", "current season")

    st.subheader("Backtest — 2025-26 validation split (not live)")
    st.caption(
        "These are the chronological validation figures from models/metrics.json "
        f"(trained only on seasons before {backtest.get('season', '2025-26')}); "
        "they are a backtest, clearly separated from the live pre-deadline track record below."
    )
    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("Model MAE", f"{backtest['model_mae']:.3f}" if backtest.get("model_mae") is not None else "—")
    bc2.metric("Naive baseline MAE", f"{backtest['naive_mae']:.3f}" if backtest.get("naive_mae") is not None else "—")
    bc3.metric("FPL xP MAE", f"{backtest['fpl_xp_mae']:.3f}" if backtest.get("fpl_xp_mae") is not None else "—")
    bc4.metric("Sample size (n rows)", f"{int(backtest['n_rows']):,}" if backtest.get("n_rows") else "—")
    if backtest.get("caveat"):
        st.warning(backtest["caveat"])

    st.divider()
    st.subheader(f"Live track record — {season} (pre-deadline snapshots only)")
    st.caption(live.get("note", "Live rows come only from immutable pre-deadline snapshots."))

    season_summary = live.get("season_to_date") or {}
    rolling = live.get("rolling") or {}
    per_gw = live.get("per_gameweek") or []
    pending = live.get("pending_snapshot_gws") or []

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Live gameweeks scored", live.get("scored_gws", 0))
    l2.metric(
        "Model MAE (season)",
        f"{season_summary['model_mae']:.3f}" if season_summary.get("model_mae") is not None else "—",
        help=f"n = {season_summary.get('n', 0):,} matched player-gameweeks",
    )
    l3.metric(
        "Naive MAE (season)",
        f"{season_summary['naive_mae']:.3f}" if season_summary.get("naive_mae") is not None else "—",
        help=f"n = {season_summary.get('naive_n', 0):,}",
    )
    l4.metric(
        "FPL xP MAE (season)",
        f"{season_summary['fpl_xp_mae']:.3f}" if season_summary.get("fpl_xp_mae") is not None else "—",
        help=f"n = {season_summary.get('fpl_xp_n', 0):,}",
    )

    if not per_gw:
        st.info(
            "No live snapshots have been scored yet. The scheduled collector captures one "
            "immutable prediction snapshot before each upcoming deadline and scores it once "
            "that gameweek's ledger result is committed — earlier gameweeks are deliberately "
            "not backfilled or retro-fitted."
        )
        if pending:
            st.caption(
                "Pre-deadline snapshots captured but awaiting a completed ledger result: "
                + ", ".join(f"GW{g}" for g in pending)
            )
    else:
        st.subheader(f"Rolling MAE — most recent {live.get('rolling_window', 5)} scored gameweeks")
        rolling_gws = rolling.get("gws") or []
        if rolling.get("model_mae") is None:
            st.info("Rolling window not filled yet.")
        else:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Window", ", ".join(f"GW{g}" for g in rolling_gws))
            r2.metric("Model MAE", f"{rolling['model_mae']:.3f}",
                      help=f"n = {rolling.get('n', 0):,} pooled player-gameweeks")
            r3.metric("Naive MAE", f"{rolling['naive_mae']:.3f}" if rolling.get("naive_mae") is not None else "—",
                      help=f"n = {rolling.get('naive_n', 0):,}")
            r4.metric("FPL xP MAE", f"{rolling['fpl_xp_mae']:.3f}" if rolling.get("fpl_xp_mae") is not None else "—",
                      help=f"n = {rolling.get('fpl_xp_n', 0):,}")

        st.subheader("Per-gameweek live results")
        table = pd.DataFrame([
            {
                "GW": row["gw"],
                "Label": row.get("label", "live"),
                "Captured (UTC)": row.get("captured_at"),
                "Deadline (UTC)": row.get("deadline_time"),
                "n": row.get("n"),
                "Model MAE": row.get("model_mae"),
                "Naive MAE": row.get("naive_mae"),
                "FPL xP MAE": row.get("fpl_xp_mae"),
            }
            for row in per_gw
        ])
        st.dataframe(table, width="stretch", hide_index=True)
        if pending:
            st.caption(
                "Snapshots awaiting a completed ledger result: "
                + ", ".join(f"GW{g}" for g in pending)
            )

    st.divider()
    st.subheader("Walk-forward evaluation — 2026-27 GWs 1-16 (evaluation only, not live)")
    st.caption(
        "Models retrained per target gameweek on data known before that gameweek "
        "(expanding window), evaluated on that gameweek's rows. Leakage checks confirm "
        "no GW k row's features depend on rows with GW >= k."
    )
    wf_path = os.path.join(_REPO_ROOT, "data", "scorecard", "walkforward_2026-27.json")
    if os.path.exists(wf_path):
        import json as _json
        with open(wf_path, encoding="utf-8") as f:
            wf = _json.load(f)
        if wf.get("gameweeks"):
            wf_table = pd.DataFrame([
                {
                    "GW": row["gw"],
                    "n": row["n"],
                    "Model MAE": row["model_mae"],
                    "Naive MAE": row["naive_mae"],
                }
                for row in wf["gameweeks"]
            ])
            st.dataframe(wf_table, width="stretch", hide_index=True)
            if wf.get("pooled"):
                st.caption(
                    f"Pooled (row-level) over {wf['pooled'].get('n', 0):,} matched "
                    f"player-gameweeks: model MAE {wf['pooled'].get('model_mae')} "
                    f"vs naive MAE {wf['pooled'].get('naive_mae')}."
                )
        leakage_ok = all(c.get("ok") for c in (wf.get("leakage_checks") or []))
        st.caption(f"Leakage checks passed: {leakage_ok}")
    else:
        st.info("Walk-forward report not found (data/scorecard/walkforward_2026-27.json).")

    st.divider()
    st.subheader("Honesty rules")
    for rule in card.get("honesty_rules") or []:
        st.markdown(f"- {rule}")
    st.caption(f"Scorecard generated at {card.get('generated_at', 'unknown time')}.")
