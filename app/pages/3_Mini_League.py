"""Mini-league rival differentials and threat flags (#12).

Enter a classic mini-league ID (and optionally your own team ID, or reuse the
ID loaded on the Team Lookup page) to see standings, rival squads for the top
N rivals, effective ownership vs your squad with model xP attached, and rival
threat flags. Read-only public FPL API; IDs stay in this browser session only.
Large leagues are capped/sampled with an explicit honest note."""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared import (
    LEAGUE_MAX_RIVAL_SQUADS,
    LeagueLookupError,
    build_league_analysis,
    completed_gameweeks,
    default_target_gameweek,
    fetch_league_bundle,
    inject_shared_css,
    model_predictions_for_gw,
    render_sidebar,
)

st.set_page_config(
    page_title="FPL Analytics — Mini-League Rivals",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_shared_css()
render_sidebar()

st.markdown("""
<div class="app-hero">
<h1>⚔️ Mini-League Rivals</h1>
<p>Enter a classic mini-league ID to load standings and the squads of the top
rivals, then compare their players against your own squad. Effective ownership,
differentials and rival threat flags are computed only over the squads actually
fetched (capped for large leagues — see the note on each result). Read-only
public FPL API; IDs are session-only.</p>
</div>
""", unsafe_allow_html=True)

gws = completed_gameweeks()
initial_team = str(st.session_state.get("team_lookup_entry_id", ""))
initial_league = str(st.session_state.get("league_lookup_id", ""))

col_l, col_t, col_gw, col_n = st.columns([2, 2, 2, 1])
with col_l:
    raw_league = st.text_input(
        "Mini-league ID", value=initial_league, key="league_lookup_id_input",
        placeholder="e.g. 123456",
    )
with col_t:
    raw_team = st.text_input(
        "Your team ID (optional)", value=initial_team, key="league_lookup_team_input",
        placeholder="reuses Team Lookup ID if blank",
    )
with col_gw:
    selected_gw = st.selectbox(
        "Gameweek to load squads", gws if gws else [1], index=len(gws) - 1 if gws else 0,
        key="league_lookup_gw_input",
    )
with col_n:
    n_rivals = st.number_input(
        "Top N rivals", min_value=1, max_value=LEAGUE_MAX_RIVAL_SQUADS,
        value=min(5, LEAGUE_MAX_RIVAL_SQUADS), step=1, key="league_lookup_n_input",
    )

load_clicked = st.button("Load mini-league", key="load_league_btn", type="primary")
if load_clicked:
    league_text = (raw_league or "").strip()
    team_text = (raw_team or "").strip()
    error = None
    if not league_text.isdigit() or int(league_text) <= 0:
        error = "Mini-league ID must be a positive whole number."
    elif team_text and (not team_text.isdigit() or int(team_text) <= 0):
        error = "Your team ID must be a positive whole number (or left blank)."
    if error:
        st.error(error)
        st.session_state.pop("league_lookup_loaded", None)
    else:
        league_id = int(league_text)
        user_id = int(team_text) if team_text else None
        try:
            with st.spinner("Loading standings and rival squads from the public FPL API..."):
                fetch_league_bundle(league_id, user_id, int(selected_gw), int(n_rivals))
            st.session_state["league_lookup_id"] = league_id
            if user_id:
                st.session_state["team_lookup_entry_id"] = user_id
            st.session_state["league_lookup_loaded"] = {
                "league_id": league_id,
                "user_entry_id": user_id,
                "gw": int(selected_gw),
                "n_rivals": int(n_rivals),
            }
        except LeagueLookupError as exc:
            st.error(str(exc))
            st.session_state.pop("league_lookup_loaded", None)

loaded = st.session_state.get("league_lookup_loaded")
if loaded:
    try:
        bundle = fetch_league_bundle(
            int(loaded["league_id"]), loaded.get("user_entry_id"),
            int(loaded["gw"]), int(loaded["n_rivals"]),
        )
    except LeagueLookupError as exc:
        st.error(str(exc))
        bundle = None
    if bundle:
        predictions = model_predictions_for_gw()
        try:
            from shared import _load_bootstrap
            bootstrap = _load_bootstrap()
        except Exception:
            bootstrap = {}
        analysis = build_league_analysis(bundle, bootstrap, predictions)

        st.subheader(analysis["league_name"])
        st.caption(f"Picks GW{analysis['gw']} · Model xP for GW{default_target_gameweek()}")
        for note in analysis["notes"]:
            st.caption(f"ℹ️ {note}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Standings shown", len(analysis["standings"]))
        m2.metric("Rival squads loaded", analysis["n_rivals_loaded"])
        m3.metric("Managers in EO sample", analysis["n_managers_sampled"])
        m4.metric("Threat flags", len(analysis["threats"]))

        st.markdown("#### Standings")
        if analysis["standings"]:
            standings_df = pd.DataFrame(analysis["standings"])[[
                "rank", "team_name", "manager", "gw_points", "total", "is_you",
            ]].rename(columns={
                "rank": "Rank", "team_name": "Team", "manager": "Manager",
                "gw_points": f"GW{analysis['gw']} pts", "total": "Total", "is_you": "You",
            })
            st.dataframe(standings_df, width="stretch", hide_index=True)
        if analysis["standings_capped"]:
            st.warning(
                "This is a large league: only the top entries returned by the capped standings "
                "fetch are shown, so ownership figures describe the sampled rivals only."
            )

        st.markdown("#### Rival threat flags")
        st.caption(
            "Flagged when a sampled rival captained the player or at least half of the sampled "
            "rivals own them, and the player is NOT in your squad (or no user squad was loaded)."
        )
        if analysis["threats"]:
            threat_df = pd.DataFrame(analysis["threats"])[[
                "name", "position", "team", "model_xp", "rival_owned_count",
                "rival_ownership_pct", "rival_captain_count", "effective_ownership_pct",
                "threat_flag",
            ]].rename(columns={
                "name": "Player", "position": "Pos", "team": "Team",
                "model_xp": "Model xP", "rival_owned_count": "Rivals owning",
                "rival_ownership_pct": "Rival own %",
                "rival_captain_count": "Rival captains",
                "effective_ownership_pct": "EO % (sample)", "threat_flag": "Why flagged",
            })
            st.dataframe(threat_df.round(2), width="stretch", hide_index=True)
        else:
            st.success("No rival threat flags in the sampled squads.")

        st.markdown("#### Differentials vs your squad")
        st.caption(
            "Players owned by sampled rivals but not you (with model xP), plus players you "
            "own that no sampled rival has. Model xP is for the upcoming gameweek."
        )
        rival_diff = pd.DataFrame(analysis["rival_differentials"])
        if not rival_diff.empty:
            st.markdown("**Rival-owned, not in your squad**")
            cols = ["name", "position", "team", "model_xp", "rival_owned_count",
                    "rival_ownership_pct", "effective_ownership_pct", "threat_flag"]
            st.dataframe(
                rival_diff[[c for c in cols if c in rival_diff.columns]].rename(columns={
                    "name": "Player", "position": "Pos", "team": "Team",
                    "model_xp": "Model xP", "rival_owned_count": "Rivals owning",
                    "rival_ownership_pct": "Rival own %",
                    "effective_ownership_pct": "EO % (sample)", "threat_flag": "Flag",
                }),
                width="stretch", hide_index=True,
            )
        else:
            st.caption("No rival-owned differentials found in the sampled squads.")

        your_diff = pd.DataFrame(analysis["your_differentials"])
        if analysis["has_user_squad"] and not your_diff.empty:
            st.markdown("**Your differentials — not owned by any sampled rival**")
            st.dataframe(
                your_diff[["name", "position", "team", "model_xp", "effective_ownership_pct"]]
                .rename(columns={
                    "name": "Player", "position": "Pos", "team": "Team",
                    "model_xp": "Model xP", "effective_ownership_pct": "EO % (sample)",
                }),
                width="stretch", hide_index=True,
            )

        if analysis["top_model_differentials"]:
            st.markdown("**Highest model xP players not in your squad**")
            top_df = pd.DataFrame(analysis["top_model_differentials"])
            st.dataframe(
                top_df[[
                    c for c in ("name", "position", "team", "cost", "model_xp",
                                "rival_owned_count", "rival_ownership_pct")
                    if c in top_df.columns
                ]].rename(columns={
                    "name": "Player", "position": "Pos", "team": "Team",
                    "cost": "Price (£m)", "model_xp": "Model xP",
                    "rival_owned_count": "Rivals owning", "rival_ownership_pct": "Rival own %",
                }),
                width="stretch", hide_index=True,
            )

        st.markdown("#### Effective ownership — sampled squads")
        if analysis["ownership"]:
            own_df = pd.DataFrame(analysis["ownership"])
            st.dataframe(
                own_df[[
                    c for c in (
                        "name", "position", "team", "model_xp", "rival_owned_count",
                        "rival_ownership_pct", "user_owned", "effective_ownership_pct",
                        "threat_flag",
                    ) if c in own_df.columns
                ]].rename(columns={
                    "name": "Player", "position": "Pos", "team": "Team",
                    "model_xp": "Model xP", "rival_owned_count": "Rivals owning",
                    "rival_ownership_pct": "Rival own %", "user_owned": "In your squad",
                    "effective_ownership_pct": "EO % (sample)", "threat_flag": "Flag",
                }),
                width="stretch", hide_index=True,
            )
        st.caption(
            "Privacy: mini-league and team IDs are kept only in this browser session. "
            "Nothing about the looked-up league is stored server-side."
        )
else:
    st.info(
        "Enter a classic mini-league ID above (and optionally your team ID) to load "
        "standings, sampled rival squads, differentials and threat flags."
    )
