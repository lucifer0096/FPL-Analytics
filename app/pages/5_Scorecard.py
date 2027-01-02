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

from shared import (
    inject_shared_css,
    load_scorecard,
    render_empty_state,
    render_footer,
    render_sidebar,
)


def _section_tag(css_class: str, label: str) -> None:
    st.markdown(f'<span class="fpl-section-tag {css_class}">{label}</span>', unsafe_allow_html=True)


def _mae_trend_chart(rows, title: str) -> None:
    """Per-GW MAE trend (model vs naive lines) with a text summary caption
    serving as the chart's alt-text (Muse #18 accessibility)."""
    if not rows:
        return
    frame = pd.DataFrame([
        {"GW": r["gw"], "Model MAE": r.get("model_mae"), "Naive MAE": r.get("naive_mae")}
        for r in rows
    ]).sort_values("GW")
    st.markdown(f"**{title}**")
    st.line_chart(frame.set_index("GW")[["Model MAE", "Naive MAE"]], width="stretch")
    first, last = frame.iloc[0], frame.iloc[-1]
    st.caption(
        f"Chart summary: model MAE from {first['Model MAE']} (GW{int(first['GW'])}) "
        f"to {last['Model MAE']} (GW{int(last['GW'])}); "
        f"naive MAE from {first['Naive MAE']} to {last['Naive MAE']} over the same gameweeks. "
        "Lower is better."
    )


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

    _section_tag("fpl-tag-backtest", "Backtest")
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
    _section_tag("fpl-tag-live", "Live")
    st.subheader(f"Live track record — {season} (pre-deadline snapshots only)")
    st.caption(live.get("note", "Live rows come only from immutable pre-deadline snapshots."))

    season_summary = live.get("season_to_date") or {}
    rolling = live.get("rolling") or {}
    per_gw = live.get("per_gameweek") or []
    pending = live.get("pending_snapshot_gws") or []
    missed = live.get("missed_snapshot_gws") or []
    if missed:
        st.error(
            "Missed pre-deadline snapshot for "
            + ", ".join(f"GW{g}" for g in missed)
            + " — that gameweek can never be scored live (snapshots are "
            "write-once and refuse capture after the deadline; they are never "
            "backfilled). The live record above is incomplete until the "
            "capture gap is fixed."
        )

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
        render_empty_state(
            "No live snapshots scored yet",
            "The scheduled collector captures one immutable prediction snapshot before each "
            "upcoming deadline and scores it once that gameweek's ledger result is committed "
            "— earlier gameweeks are deliberately not backfilled or retro-fitted.",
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

        _mae_trend_chart(per_gw, "Live per-gameweek MAE trend")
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

    st.subheader("Live calibration & drift (auto-scored snapshots)")
    drift = live.get("drift") or {}
    calibration = live.get("calibration") or {}
    if drift.get("status") == "alert":
        st.error("Drift alerts: " + "; ".join(drift.get("alerts") or []))
    elif drift.get("status") == "ok":
        st.caption("Drift: ok — rolling model MAE beats naive and pooled bias is within threshold.")
    else:
        st.caption(
            "Drift: insufficient live data yet (needs at least "
            f"{(drift.get('thresholds') or {}).get('min_scored_gws_for_alerts', 2)} scored gameweeks)."
        )
    if calibration.get("bins"):
        st.caption(
            f"Pooled live calibration over n={calibration.get('n', 0):,} rows: "
            f"mean predicted {calibration.get('mean_predicted')} vs mean actual "
            f"{calibration.get('mean_actual')} (bias {calibration.get('mean_bias')})."
        )
        st.dataframe(
            pd.DataFrame([
                {
                    "Predicted band": b["band"],
                    "n": b["n"],
                    "Mean predicted": b["mean_predicted"],
                    "Mean actual": b["mean_actual"],
                }
                for b in calibration["bins"]
            ]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    _section_tag("fpl-tag-walkforward", "Walk-forward")
    st.subheader("Walk-forward evaluation — 2026-27 GWs 1-16 (evaluation only, not live)")
    st.caption(
        "Models retrained per target gameweek on data known before that gameweek "
        "(expanding window), evaluated on that gameweek's rows. Leakage checks confirm "
        "no GW k row's features depend on rows with GW >= k."
    )
    wf = card.get("walk_forward") or {}
    if wf:
        if wf.get("gameweeks"):
            _mae_trend_chart(wf["gameweeks"], "Walk-forward per-gameweek MAE trend (GW1–16)")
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
        st.info("Walk-forward report not found in the scorecard (data/scorecard/walkforward_2026-27.json).")

    st.divider()
    _section_tag("fpl-tag-walkforward", "Walk-forward")
    st.subheader("Error decomposition — where the model wins and loses (walk-forward)")
    st.caption(
        "Subgroup MAE from the same GW1-16 walk-forward evaluation (not live results). "
        "Δ = model MAE − naive MAE; negative means the model beat naive in that subgroup. "
        "TrialGate reference split: played 1.9756 vs 2.2756 (model wins), "
        "did-not-play 0.4702 vs 0.3341 (model loses) — see the participation table."
    )
    ed = card.get("error_decomposition") or {}
    if ed and ed.get("decompositions"):
        for dim_name, groups in ed["decompositions"].items():
            st.markdown(f"**{dim_name.replace('_', ' ').title()}**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Subgroup": label,
                        "n": stats.get("n"),
                        "Model MAE": stats.get("model_mae"),
                        "Naive MAE": stats.get("naive_mae"),
                        "Δ (model − naive)": stats.get("delta_model_minus_naive"),
                    }
                    for label, stats in groups.items()
                ]),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("Error decomposition not found in the scorecard (data/scorecard/error_decomposition_2026-27.json).")

    st.divider()
    st.subheader("Honesty rules")
    for rule in card.get("honesty_rules") or []:
        st.markdown(f"- {rule}")
    st.caption(f"Scorecard generated at {card.get('generated_at', 'unknown time')}.")
    render_footer()
