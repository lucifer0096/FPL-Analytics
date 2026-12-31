"""Team-ID lookup (#10): enter any public FPL team ID and see that team's
real squad with model xP, recommended captain/bench order and transfer
suggestions from the existing optimizers. No login; the team ID lives only
in this browser session (st.session_state) and nothing is written to disk."""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared import (
    TeamLookupError,
    build_team_lookup_squad,
    completed_gameweeks,
    default_target_gameweek,
    fetch_team_lookup,
    inject_shared_css,
    model_predictions_for_gw,
    recommend_team_lineup,
    render_pitch,
    render_sidebar,
    suggest_team_transfers,
    xp_interval_text,
)

st.set_page_config(
    page_title="FPL Analytics — Team Lookup",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_shared_css()
render_sidebar()

st.markdown("""
<div class="app-hero">
<h1>🔎 Team Lookup</h1>
<p>Enter any public FPL team ID to see that team's real squad with the model's
expected points per player, a recommended captain and bench order, and transfer
suggestions from the existing optimizer. Read-only via the public FPL API — no
login, and the ID is kept only in this browser session.</p>
</div>
""", unsafe_allow_html=True)

gws = completed_gameweeks()
default_gw = gws[-1] if gws else 1
initial_id = str(st.session_state.get("team_lookup_entry_id", ""))

col_id, col_gw, col_btn = st.columns([3, 2, 1])
with col_id:
    raw_id = st.text_input(
        "FPL team ID", value=initial_id, key="team_lookup_id_input",
        placeholder="e.g. 1234567",
    )
with col_gw:
    selected_gw = st.selectbox(
        "Gameweek to load", gws if gws else [1], index=len(gws) - 1 if gws else 0,
        key="team_lookup_gw_input",
    )
with col_btn:
    st.write("")
    load_clicked = st.button("Load team", key="load_team_lookup_btn", type="primary")

if load_clicked:
    text = (raw_id or "").strip()
    if not text.isdigit() or int(text) <= 0:
        st.error("Team ID must be a positive whole number.")
        st.session_state.pop("team_lookup_loaded", None)
    else:
        entry_id = int(text)
        try:
            with st.spinner("Loading team from the public FPL API..."):
                fetch_team_lookup(entry_id, int(selected_gw))
            # Session-only: no file, no database, no server-side persistence.
            st.session_state["team_lookup_entry_id"] = entry_id
            st.session_state["team_lookup_loaded"] = {
                "entry_id": entry_id, "gw": int(selected_gw),
            }
            st.session_state.pop("team_lookup_transfer_cache", None)
        except TeamLookupError as exc:
            st.error(str(exc))
            st.session_state.pop("team_lookup_loaded", None)

loaded = st.session_state.get("team_lookup_loaded")
if loaded:
    entry_id = int(loaded["entry_id"])
    gw = int(loaded["gw"])
    try:
        data = fetch_team_lookup(entry_id, gw)
    except TeamLookupError as exc:
        st.error(str(exc))
        data = None

    if data:
        entry = data["entry"]
        target_gw = default_target_gameweek()
        predictions = model_predictions_for_gw()
        bootstrap = None
        try:
            from shared import _load_bootstrap
            bootstrap = _load_bootstrap()
        except Exception:
            bootstrap = None
        squad = build_team_lookup_squad(data["picks"], bootstrap or {}, predictions)
        squad, rec = recommend_team_lineup(squad)

        team_name = entry.get("name") or f"Team {entry_id}"
        manager = " ".join(
            part for part in (entry.get("player_first_name"), entry.get("player_last_name")) if part
        ).strip()
        st.subheader(f"{team_name}")
        st.caption(
            (f"Manager: {manager} · " if manager else "")
            + f"Team ID {entry_id} · Picks GW{gw} · Model xP for GW{target_gw}"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall points", entry.get("summary_overall_points", "—"))
        rank = entry.get("summary_overall_rank")
        c2.metric("Overall rank", f"{int(rank):,}" if isinstance(rank, (int, float)) else "—")
        c3.metric("Squad cost", f"£{squad['cost'].sum():.1f}m" if not squad.empty else "—")
        c4.metric(
            "Recommended XI xP",
            f"{rec['recommended_starting_xp']:.1f}" if rec.get("recommended_starting_xp") is not None else "—",
        )

        if predictions.empty:
            st.warning(
                "Model xP is unavailable in this environment, so player values fall back "
                "to FPL's own ep_next where available."
            )
        else:
            st.caption(
                f"Model xP comes from this project's trained LightGBM model using only "
                f"data up to GW{target_gw - 1} (leak-free, no results from GW{target_gw} or later)."
            )

        if rec.get("note"):
            st.caption(rec["note"])

        if rec.get("captain"):
            cap = rec["captain"]
            vice = rec.get("vice")
            st.markdown(
                f"**Suggested captain:** {cap['name']} ({cap['position']}, {cap['team']}) — "
                f"{cap['model_xp']:.2f} model xP{xp_interval_text(cap['model_xp'])}"
                + (
                    f" · **Vice:** {vice['name']} — {vice['model_xp']:.2f} model xP{xp_interval_text(vice['model_xp'])}"
                    if vice else ""
                )
            )
        if rec.get("bench_order"):
            bench_txt = ", ".join(
                f"{b['order']}. {b['name']} ({b['position']}, {b['model_xp']:.2f} xP)"
                for b in rec["bench_order"]
            )
            st.markdown(f"**Recommended bench order:** {bench_txt}")
        if rec.get("recommended_starting_xp") is not None and rec.get("gain_vs_recorded") is not None:
            if rec["gain_vs_recorded"] > 0.05:
                st.caption(
                    f"Recommended XI xP {rec['recommended_starting_xp']:.2f} vs the team's recorded "
                    f"starters {rec['current_starting_xp']:.2f} (+{rec['gain_vs_recorded']:.2f})."
                )
            else:
                st.caption(
                    f"Recommended XI xP {rec['recommended_starting_xp']:.2f} matches or trails the "
                    f"recorded starters ({rec['current_starting_xp']:.2f})."
                )

        st.markdown("#### Squad — model xP per player")
        if not squad.empty:
            display = squad.copy()
            display["Role"] = display.apply(
                lambda r: (
                    "Start (recommended)" if r["recommended_starting_xi"]
                    else f"Bench {int(r['recommended_bench_order']) if pd.notna(r['recommended_bench_order']) else ''}".strip()
                ),
                axis=1,
            )
            display["Recorded"] = display.apply(
                lambda r: (
                    "C" if r["is_captain"] else ("V" if r["is_vice_captain"] else ("Start" if r["in_starting_xi"] else "Bench"))
                ),
                axis=1,
            )
            fixture = display.apply(
                lambda r: (
                    f"{'vs' if r.get('was_home') else '@'} {r.get('opponent')} ({int(r['fixture_difficulty'])})"
                    if pd.notna(r.get("fixture_difficulty")) and r.get("opponent")
                    else "—"
                ),
                axis=1,
            )
            display["Fixture"] = fixture
            display["xp_80_interval"] = display["model_xp"].map(
                lambda v: xp_interval_text(v).strip(" ()").replace("80% interval ", "") or "—"
            )
            table = display[[
                "name", "position", "team", "cost", "model_xp", "xp_80_interval", "fpl_ep_next",
                "Fixture", "xp_source", "Recorded", "Role",
            ]].rename(columns={
                "name": "Player", "position": "Pos", "team": "Team",
                "cost": "Price (£m)", "model_xp": "Model xP", "xp_80_interval": "xP 80% interval",
                "fpl_ep_next": "FPL ep_next", "xp_source": "xP source",
            })
            st.dataframe(table.round({"Price (£m)": 1, "Model xP": 2, "FPL ep_next": 2}),
                         width="stretch", hide_index=True)

        st.markdown("#### Pitch view — xP heat & recorded captain")
        if not squad.empty and "predicted_points" in squad.columns:
            render_pitch(squad, top_player_badge="Highest xP")
            st.caption(
                "Green heat strip under each player's points scales with model xP relative to "
                "this squad's best. The gold ring and C badge mark the recorded captain "
                "(VC = vice-captain); the star marks the highest-xP player."
            )
        else:
            st.caption("Pitch view needs model xP predictions for this gameweek.")

        st.markdown("#### Transfer suggestions")
        st.caption(
            "Solved with the existing PuLP transfer optimizer against the model's "
            f"GW{target_gw} xP pool; unavailable players are excluded as transfer-in targets."
        )
        tcol1, tcol2, tcol3 = st.columns([2, 2, 2])
        with tcol1:
            free_transfers = st.number_input(
                "Free transfers available", min_value=0, max_value=5, value=1, step=1,
                key="team_lookup_ft",
            )
        with tcol2:
            unlimited = st.checkbox("Wildcard / Free Hit (unlimited transfers)", key="team_lookup_unlimited")
        with tcol3:
            st.write("")
            solve_clicked = st.button("Suggest transfers", key="team_lookup_transfers_btn")

        cache_key = (entry_id, gw, int(free_transfers), bool(unlimited), int(target_gw))
        cache = st.session_state.get("team_lookup_transfer_cache") or {}
        if solve_clicked or (loaded and cache_key not in cache):
            with st.spinner("Solving transfer suggestions..."):
                cache[cache_key] = suggest_team_transfers(
                    squad, predictions, bootstrap or {}, data["picks"],
                    free_transfers=int(free_transfers),
                    unlimited_transfers=bool(unlimited),
                )
            st.session_state["team_lookup_transfer_cache"] = cache
        result = cache.get(cache_key)

        if result is None:
            st.info("Transfer suggestions are not available yet.")
        elif result.get("error"):
            st.warning(result["error"])
        elif not result.get("transfers_in"):
            st.success("No transfer clears the optimizer's gain threshold — holding is optimal.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Transfers suggested", len(result["transfers_in"]))
            m2.metric("Hit cost", f"-{result['hit_cost']} pts")
            m3.metric("Net points gain", f"{result['net_points_gain']:+.1f}")
            m4.metric("Bank", f"£{result.get('bank', 0.0):.1f}m")
            out_rows = pd.DataFrame([
                {"Player out": r.get("name"), "Pos": r.get("position"),
                 "Team": r.get("team"), "Model xP": round(float(r.get("predicted_points", 0)), 2)}
                for r in result.get("out_players", [])
            ])
            in_rows = pd.DataFrame([
                {"Player in": r.get("name"), "Pos": r.get("position"),
                 "Team": r.get("team"), "Price (£m)": round(float(r.get("cost", 0)), 1),
                 "Model xP": round(float(r.get("predicted_points", 0)), 2)}
                for r in result.get("in_players", [])
            ])
            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("**Out**")
                st.dataframe(out_rows, width="stretch", hide_index=True)
            with cc2:
                st.markdown("**In**")
                st.dataframe(in_rows, width="stretch", hide_index=True)

        st.caption(
            "Privacy: the team ID above is kept only in this browser session (Streamlit "
            "session state). Nothing about the looked-up team is stored server-side."
        )
else:
    st.info(
        "Enter an FPL team ID above and choose a gameweek to load that team's real squad, "
        "model xP, captain/bench recommendation and transfer suggestions."
    )
