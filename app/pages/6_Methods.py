"""Methods & proof (Muse #27): one-click view of how the model works and how it is evaluated.

Surfaces existing committed artifacts/docs only — no new model logic.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared import (
    PROJECT_DIR,
    inject_shared_css,
    load_scorecard,
    render_footer,
    render_sidebar,
)

st.set_page_config(page_title="FPL Analytics — Methods & Proof", page_icon="📐", layout="wide", initial_sidebar_state="expanded")
inject_shared_css()
render_sidebar()

st.markdown("""
<div class="app-hero">
<h1>📐 Methods &amp; proof</h1>
<p>Model card, leakage controls, calibration, error decomposition, experiment log (including negative results),
TrialGate external evaluation, and data contracts. Every number here comes from committed artifacts.</p>
</div>
""", unsafe_allow_html=True)

card = load_scorecard() or {}

st.subheader("Model card (summary)")
st.markdown("""
- **Task:** predict FPL player points for the upcoming gameweek (xP), used for decision support (captain/transfer/lineup).
- **Model:** LightGBM (single-stage) on rolling form, availability, team/opponent form, fixture difficulty, and new-player baseline features. No target leakage (features use only data known before the target GW).
- **Baselines:** rolling-5 naive baseline and FPL's own `ep_next` (where shown). The model is only useful where it beats the naive baseline out-of-sample.
- **Not a guarantee:** xP is an expected value; actual points vary (injuries, rotation, variance).
""")

st.subheader("Leakage controls")
st.markdown("""
- Walk-forward evaluation retrains per target GW on data known before that GW (expanding window); GW k rows never use GW >= k features.
- Backtest (2025-26 validation) is labelled separately from walk-forward and from live; no tuning on the holdout.
- Conformal intervals are calibrated on walk-forward residuals with an expanding window (no future leakage).
""")

st.subheader("Calibration & intervals (walk-forward, labelled)")
conformal = card.get("conformal") or {}
if conformal:
    st.write({
        "label": conformal.get("label"),
        "target_coverage": conformal.get("target_coverage"),
        "expanding_coverage": conformal.get("expanding_coverage"),
        "banded_expanding_coverage": conformal.get("banded_expanding_coverage"),
        "n_calibration_rows": conformal.get("n_calibration_rows"),
    })
    bq = conformal.get("band_quantiles") or {}
    if bq:
        st.caption("Band quantiles (walk-forward residuals) used for 80% intervals:")
        st.dataframe(pd.DataFrame([{"band": k, **v} for k, v in bq.items()]), width="stretch", hide_index=True)
    st.caption("Honesty: calibrated on walk-forward residuals (expanding window); not live-verified yet. Reported separately from live.")
else:
    st.info("No conformal block found in scorecard.")

st.subheader("P(starts) availability model (display only, #29)")
_p_starts_block = None
try:
    import json as _json

    _p_path = os.path.join(PROJECT_DIR, "data", "scorecard", "p_starts_2026-27.json")
    if os.path.exists(_p_path):
        with open(_p_path, encoding="utf-8") as _f:
            _p_starts_block = _json.load(_f)
except Exception:
    _p_starts_block = None
if _p_starts_block:
    st.caption(
        f"Walk-forward calibrated ({_p_starts_block.get('window')}, n={_p_starts_block.get('n_rows'):,}). "
        "Display only -- never feeds xP. Badges: nailed-on >=0.75, likely >=0.50, "
        "rotation risk >=0.25, unlikely <0.25."
    )
    st.write({
        "base_rate_start": _p_starts_block.get("base_rate_start"),
        "brier_start_raw": _p_starts_block.get("brier_start_raw"),
        "brier_start_bucket_calibrated_same_window": _p_starts_block.get(
            "brier_start_bucket_calibrated_same_window"),
    })
    _rel = _p_starts_block.get("reliability_start") or []
    if _rel:
        st.markdown("**Reliability by raw-score bucket (observed start rate)**")
        st.dataframe(pd.DataFrame(_rel), width="stretch", hide_index=True)
else:
    st.info("No P(starts) calibration artifact found (data/scorecard/p_starts_2026-27.json).")

st.subheader("Live calibration & drift")
live = card.get("live") or {}
drift = live.get("drift") or {}
cal = live.get("calibration") or {}
st.write({"drift_status": drift.get("status"), "alerts": drift.get("alerts"), "calibration_n": cal.get("n"), "mean_bias": cal.get("mean_bias")})
if cal.get("bins"):
    st.dataframe(pd.DataFrame(cal["bins"]), width="stretch", hide_index=True)
st.caption("Live = scored pre-deadline snapshots vs actuals; backtest/walk-forward/live are never conflated.")

st.subheader("Error decomposition (where it wins/loses)")
decomp = card.get("error_decomposition") or {}
if decomp:
    st.caption("Pooled walk-forward (labelled):")
    st.write(decomp.get("pooled"))
    for key in ["by_participation", "by_minutes_bucket", "by_position", "by_price_band"]:
        rows = decomp.get(key) or []
        if rows:
            st.markdown(f"**{key.replace('_',' ').title()}**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.info("No error decomposition block found.")

st.subheader("Experiment log (incl. negative results)")
exp_path = os.path.join(PROJECT_DIR, "docs", "EXPERIMENT_LOG.md")
if os.path.exists(exp_path):
    st.markdown(open(exp_path, encoding="utf-8").read())
else:
    st.info("docs/EXPERIMENT_LOG.md not found.")

st.subheader("TrialGate external evaluation")
st.markdown("""
Independent reproduction by [Dev Garg's TrialGate](https://github.com/gargdev07/trialgate) from committed exports
(`data/exports/trialgate/trialgate_export.csv`, `trialgate_export_two_stage.csv`). Walk-forward GW1-16, pooled
model 1.1685 vs naive 1.2347 (n=10,636); subgroup split (played model wins, did-not-play model loses) reproduced.
See README 'TrialGate External Evaluation' and the experiment log.
""")

st.subheader("Data contracts")
contract_path = os.path.join(PROJECT_DIR, "src", "collector", "contracts.py")
if os.path.exists(contract_path):
    st.caption("Source: src/collector/contracts.py (schema/range validation; missing stays missing).")
    st.code(open(contract_path, encoding="utf-8").read()[:4000], language="python")
else:
    st.info("contracts.py not found.")

render_footer()
