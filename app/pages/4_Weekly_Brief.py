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
    render_footer,
    render_sidebar,
)


def _brief_summary_card(text: str) -> dict:
    """Parse the shareable one-glance summary from a committed brief:
    title line, generated/deadline line, and the top captaincy candidate
    (first table row under the Captaincy heading). All values come from the
    brief file itself -- nothing is recomputed or invented."""
    lines = [ln.rstrip() for ln in (text or "").splitlines()]
    title = next((ln.lstrip("# ").strip() for ln in lines if ln.startswith("# ")), "Weekly Brief")
    generated = ""
    for ln in lines[:6]:
        if "Generated" in ln:
            generated = ln.strip().lstrip("> ").strip()
            break
    top_captain = ""
    in_captaincy = False
    for ln in lines:
        if ln.startswith("## Captaincy"):
            in_captaincy = True
            continue
        if in_captaincy and ln.startswith("## "):
            break
        if in_captaincy and ln.startswith("|") and "Player" not in ln and "---" not in ln:
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cells and cells[0]:
                top_captain = cells[0]
                if len(cells) > 4:
                    top_captain = f"{cells[0]} ({cells[4]} xP)"
            break
    return {"title": title, "generated": generated, "top_captain": top_captain}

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
        summary = _brief_summary_card(text)
        with st.container(border=True):
            st.markdown(f"**{summary['title']}**")
            if summary["generated"]:
                st.caption(summary["generated"])
            if summary["top_captain"]:
                st.markdown(f"Top captaincy pick by model xP: **{summary['top_captain']}**")
            st.download_button(
                "Download brief (.md) — shareable",
                data=text,
                file_name=os.path.basename(chosen["path"]),
                mime="text/markdown",
            )
        st.markdown(text)
    else:
        st.warning("Could not read the selected brief file.")
    with st.expander("Archive contents"):
        st.dataframe(
            [{"Brief": e["label"], "File": os.path.relpath(e["path"], os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))}
             for e in archive],
            width="stretch", hide_index=True,
        )

render_footer()
