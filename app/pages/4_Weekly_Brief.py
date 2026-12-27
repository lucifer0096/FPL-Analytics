"""Weekly Gameweek brief archive (#11).

Every gameweek the scheduled collector writes a committed markdown brief to
data/briefs/{season}/gw{gw}.md (captaincy, fixture swings, price risers/
fallers, chip-timing note). This page renders the latest brief and lets you
browse the archive — completely offline from the committed files."""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared import (
    inject_shared_css,
    load_brief_archive,
    read_brief_markdown,
    render_sidebar,
)

st.set_page_config(
    page_title="FPL Analytics — Weekly Brief",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_shared_css()
render_sidebar()

st.markdown("""
<div class="app-hero">
<h1>📰 Weekly Gameweek Brief</h1>
<p>A short brief generated automatically for each gameweek from this project's
xP model and collector data — top captaincy options, fixture swings across the
next five gameweeks, price risers/fallers, and a chip-timing note. Every past
brief is archived in the repository and browsable here.</p>
</div>
""", unsafe_allow_html=True)

archive = load_brief_archive()
if not archive:
    st.info(
        "No briefs have been generated yet. The scheduled collector workflow writes "
        "one committed markdown brief per gameweek to data/briefs/; run it (or "
        "src/collector/refresh_dashboard_fallbacks.py) to generate the current one."
    )
else:
    labels = [entry["label"] for entry in archive]
    selected = st.selectbox(
        "Brief archive (newest first)", list(range(len(archive))),
        format_func=lambda idx: labels[idx], index=0, key="brief_archive_select",
    )
    chosen = archive[int(selected)]
    st.caption(
        f"Showing {chosen['label']} · committed file: "
        f"data/briefs/{chosen['season']}/gw{chosen['gw']}.md"
    )
    text = read_brief_markdown(chosen["path"])
    if text:
        st.markdown(text)
    else:
        st.warning("Could not read the selected brief file.")
    with st.expander("Archive contents"):
        st.dataframe(
            [{"Brief": e["label"], "File": os.path.relpath(e["path"], os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))}
             for e in archive],
            width="stretch", hide_index=True,
        )
