"""Offline checks for the dashboard itself -- everything here runs WITHOUT
network access and WITHOUT the gitignored data/raw/ snapshot, i.e. under the
exact conditions a fresh CI checkout or a Streamlit Cloud deploy has (the
committed data/dashboard_* fallbacks only).

Complements app/test_shared_live.py (which needs FPL's real API and is
excluded from the default run by pytest.ini's `-m "not live"`): this file is
in the DEFAULT test run, because these are the checks that would have caught
a rendering bug before it reached production.

Run: pytest app/test_app_offline.py
"""

import ast
import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared  # noqa: E402
from test_shared_live import _simulate_api_outage  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
HOME_PAGE = APP_DIR / "app.py"
HISTORICAL_PAGE = APP_DIR / "pages" / "1_Historical_and_Model.py"


def _shared_exports():
    """Every name shared.py currently binds -- defined in it, imported into
    it, or assigned at module level."""
    tree = ast.parse((APP_DIR / "shared.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def test_shared_provides_every_name_the_app_imports():
    """Import contract: shared.py is this app's re-export hub, and its own
    imports can look unused from inside it (they ARE unused inside it -- the
    pages consume them). Lint autofixes and drive-by cleanups both happily
    delete such a line, which only shows up as an ImportError the moment the
    app starts -- this pins that contract statically instead."""
    provided = _shared_exports()
    consumers = [HOME_PAGE, HISTORICAL_PAGE, APP_DIR / "test_shared_live.py", Path(__file__)]
    missing = []
    for consumer in consumers:
        tree = ast.parse(consumer.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "shared":
                for alias in node.names:
                    if alias.name != "*" and (alias.asname or alias.name) not in provided:
                        missing.append(f"{consumer.name}: {(alias.asname or alias.name)}")
    assert not missing, (
        "shared.py no longer provides name(s) other files import from it: "
        + ", ".join(sorted(missing))
    )


def test_due_a_goal_ranks_underperformers_and_keeps_its_floor(monkeypatch):
    """The xG 'due a goal' board ranks by ACTUAL minus EXPECTED goals+
    assists (most negative first), applies its stated minutes floor, and
    skips players who created no chances -- every number is arithmetic on
    FPL's own fields, never an invented stat."""
    payload = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [
            # Underperformer: 2 actual from 5.0 expected -> -3.0, first.
            {"id": 1, "first_name": "A", "second_name": "Under",
             "element_type": 3, "team": 1, "minutes": 900,
             "expected_goals": 4.0, "expected_assists": 1.0,
             "goals_scored": 1, "assists": 1},
            # Overperformer: 6 actual from 2.0 expected -> +4.0, second.
            {"id": 2, "first_name": "B", "second_name": "Over",
             "element_type": 4, "team": 1, "minutes": 900,
             "expected_goals": 1.5, "expected_assists": 0.5,
             "goals_scored": 5, "assists": 1},
            # Below the minutes floor -> excluded entirely.
            {"id": 3, "first_name": "C", "second_name": "Bench",
             "element_type": 2, "team": 1, "minutes": 100,
             "expected_goals": 1.0, "expected_assists": 0.0,
             "goals_scored": 0, "assists": 0},
            # No expected involvement -> created no chances, so not "due".
            {"id": 4, "first_name": "D", "second_name": "NoChance",
             "element_type": 3, "team": 1, "minutes": 900,
             "expected_goals": 0.0, "expected_assists": 0.0,
             "goals_scored": 0, "assists": 0},
        ],
    }
    monkeypatch.setattr(shared, "_load_bootstrap", lambda: payload)
    # st.cache_data persists across tests in one process: without clearing,
    # a default-args call made under another test's fake bootstrap would be
    # served here instead of this payload.
    shared.due_a_goal.clear()

    df, note = shared.due_a_goal(min_minutes=450, top_n=10)

    assert list(df["name"]) == ["A Under", "B Over"]
    assert df.loc[0, "delta"] == -3.0   # 2 actual - 5.0 expected
    assert df.loc[1, "delta"] == 4.0    # 6 actual - 2.0 expected
    assert df.loc[0, "expected"] == 5.0 and df.loc[0, "actual"] == 2
    # The note states the floor it applied instead of implying full cover.
    assert "450" in note and "2 players" in note


def test_due_a_goal_degrades_honestly_without_xg_fields(monkeypatch):
    """A bootstrap snapshot with no expected-goals fields must yield an
    empty board and a caption saying exactly why -- comparing against an
    absent column would be an invented number, which is the one thing this
    table must never do."""
    monkeypatch.setattr(
        shared, "_load_bootstrap",
        lambda: {"teams": [], "elements": [{"id": 1, "minutes": 900}]})

    shared.due_a_goal.clear()
    df, note = shared.due_a_goal()
    # Leave no fake result behind: this ran with DEFAULT args, so the empty
    # board would otherwise be served to the next default-args caller.
    shared.due_a_goal.clear()

    assert df.empty
    assert "no expected-goals fields" in note


def test_season_insights_renders_due_a_goal_section():
    """The xG table must reach the Season Insights tab with its honesty
    contract intact -- and that contract differs by data state, so the test
    asserts the invariant both states share rather than one state's text:

    - rows present  -> the derivation (in FPL's own field names), the
      stated floor, and the 'not a prediction' clause are all on screen;
    - no player yet -> the shortfall caption naming the floor instead.

    Which state you get depends on which bootstrap `_load_bootstrap()`
    serves (a local data/raw/ snapshot when one exists -- this file's
    docstring describes CI, where data/raw/ is absent and the committed
    fallback is used), so pinning only the row-bearing text would make
    this test environment-dependent."""
    shared.due_a_goal.clear()
    at = _run(HOME_PAGE)
    assert not at.exception, "\n".join(e.message for e in at.exception)
    headers = [h.value for h in at.subheader]
    assert any("Due a goal" in h for h in headers), (
        "the xG section never reached the Season Insights tab")

    captions = " ".join(c.value for c in at.caption)
    drew_rows = "ACTUAL minus EXPECTED" in captions
    stated_shortfall = "No player has reached" in captions
    assert drew_rows or stated_shortfall, (
        "neither the xG table's caption nor its shortfall caption rendered")

    if drew_rows:
        # The derivation is stated in FPL's own field names, not hand-waved.
        assert "expected goals+assists" in captions.lower()
        # The clause that keeps this a signal rather than a prediction.
        assert "NOT a prediction" in captions
    # The applied floor is stated whichever branch ran.
    assert "minutes" in captions, "the applied floor is never stated"


def _run(page: Path) -> AppTest:
    """Renders a page with every live FPL call forced to fail, so only the
    committed fallback files can satisfy it (the deploy/CI situation)."""
    originals = _simulate_api_outage()
    try:
        at = AppTest.from_file(str(page), default_timeout=300)
        at.run()
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)
    assert not at.exception, "\n".join(e.message for e in at.exception)
    return at


def test_home_page_renders_offline():
    at = _run(HOME_PAGE)
    assert len(at.tabs) == 8, "expected all 8 Home tabs to render"

    # The fixtures tab's "n of yours" pills only exist for matches involving
    # the built squad, so assert exactly that condition rather than the pill
    # unconditionally (a gameweek where none of your teams play legitimately
    # shows no pills). Uses the committed data/dashboard_fixtures.csv
    # fallback, so this holds under the same offline/CI conditions as _run.
    squad = (
        at.session_state["built_squad"] if "built_squad" in at.session_state else None
    )
    assert squad is not None and "team" in squad.columns, "squad missing for fixtures pills"
    events = shared._load_bootstrap().get("events", [])
    default_gw = next((e["id"] for e in events if e.get("is_next")), None) or next(
        (e["id"] for e in events if e.get("is_current")), 1
    )
    fx = shared.gameweek_fixtures(default_gw)
    squad_teams = set(squad["team"])
    involved = not fx.empty and bool(
        (squad_teams & set(fx["team_h"])) | (squad_teams & set(fx["team_a"]))
    )
    if involved:
        markdowns = [m.value for m in at.markdown]
        # Real element markup, not the bare class name (the CSS block would
        # otherwise satisfy a substring check on its own).
        assert any('<span class="fpl-mine-pill">' in md for md in markdowns), (
            "fixtures tab rendered a squad team's match without an 'n of yours' pill"
        )


def test_transfers_tab_produces_a_result_offline():
    """Regression for the KeyError: 'sell_price' that reached production:
    the Transfers results block crashed on a renamed pandas column only when
    the optimizer actually returned a transfer, which no test ever drove."""
    originals = _simulate_api_outage()
    try:
        at = AppTest.from_file(str(HOME_PAGE), default_timeout=300)
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)

        # My Squad stores the real squad for Transfers to consume; if it
        # couldn't build one offline, that itself is worth knowing.
        assert "built_squad" in at.session_state, "My Squad did not store a squad for Transfers"
        assert at.session_state["built_squad_season_gw"] == "live_squad"

        # The default (gated) solve path.
        at.button(key="find_transfers_btn_home").click()
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
        captions = [c.value for c in at.caption]
        results_shown = any(c.startswith("Bank before moves") for c in captions)
        holding = any("holding is optimal" in c for c in captions)
        assert results_shown or holding, (
            "Transfers rendered neither a result block nor a holding message; "
            f"captions were: {captions[-5:]}"
        )
        if results_shown:
            # The exact line that used to raise KeyError must render and be
            # a real formatted bank figure.
            bank_caption = next(c for c in captions if c.startswith("Bank before moves"))
            assert "£" in bank_caption and "Remaining bank" in bank_caption
            # The OUT -> delta -> IN proposal cards must actually render as
            # markup, not just the metrics row above them (a crash in the
            # card builder would already fail on at.exception above; this
            # catches the card silently not being emitted at all).
            markdowns = [m.value for m in at.markdown]
            # Match the real element markup, not the class name: the injected
            # <style> block mentions every class as a CSS selector and would
            # make a bare substring check pass even if no card rendered.
            assert any('<div class="fpl-transfer-card">' in md for md in markdowns), (
                "transfer proposal cards (OUT -> delta -> IN) did not render"
            )

        # Wildcard/Free Hit path (unlimited transfers) must not crash either.
        at.checkbox(key="unlimited_transfers_checkbox_home").set_value(True)
        at.run()
        at.button(key="find_transfers_btn_home").click()
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
        captions = [c.value for c in at.caption]
        assert any("Unlimited transfers this gameweek" in c for c in captions), (
            "unlimited-transfers caption missing after enabling the checkbox"
        )
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)


def test_historical_page_renders_offline():
    at = _run(HISTORICAL_PAGE)
    # _run already fails on any exception; also require the page's opening
    # section to have actually rendered rather than bailing out silently.
    assert [h.value for h in at.header if "Project overview" in h.value], (
        "Historical page did not render its Project overview section"
    )


def _bd_fixtures(rows: list):
    """Minimal fixtures frame for blank/double detection: FPL's own
    `event` + team ids + kickoff, which is all the detector reads."""
    import pandas as pd

    return pd.DataFrame(rows, columns=["event", "team_h", "team_a",
                                       "kickoff_time"])


def _bd_bootstrap(n_teams: int = 10) -> dict:
    return {"teams": [{"id": i, "name": f"Team{i}"}
                      for i in range(1, n_teams + 1)],
            "elements": []}


def test_blank_double_detection_finds_doubles_and_blanks(monkeypatch):
    """Detection is a count, not a guess: within one gameweek a team with
    2+ fixtures DOUBLES and a team with 0 BLANKS, and only gameweeks that
    actually contain one of those are reported -- a perfectly even
    gameweek alongside them must not appear."""
    future = "2027-03-01T15:00:00Z"
    fx = _bd_fixtures([
        # GW30: Team1/Team2 meet twice (both double); Team3,8,9,10 absent.
        {"event": 30, "team_h": 1, "team_a": 2, "kickoff_time": future},
        {"event": 30, "team_h": 1, "team_a": 2, "kickoff_time": future},
        {"event": 30, "team_h": 4, "team_a": 5, "kickoff_time": future},
        {"event": 30, "team_h": 6, "team_a": 7, "kickoff_time": future},
        # GW31: every one of the 10 teams exactly once -> even, not reported.
        {"event": 31, "team_h": 1, "team_a": 3, "kickoff_time": future},
        {"event": 31, "team_h": 2, "team_a": 4, "kickoff_time": future},
        {"event": 31, "team_h": 5, "team_a": 6, "kickoff_time": future},
        {"event": 31, "team_h": 7, "team_a": 8, "kickoff_time": future},
        {"event": 31, "team_h": 9, "team_a": 10, "kickoff_time": future},
    ])
    monkeypatch.setattr(shared, "_load_fixtures_df", lambda: fx)
    monkeypatch.setattr(shared, "_load_bootstrap", _bd_bootstrap)
    shared.blank_double_gameweeks.clear()

    rows, note = shared.blank_double_gameweeks(upcoming_only=True)

    assert [r["gw"] for r in rows] == [30], "only the affected GW should appear"
    assert rows[0]["doubles"] == ["Team1", "Team2"]
    # Blanks arrive name-sorted (plain string sort, same as every other
    # name list this app returns) -- Team10 therefore precedes Team3.
    assert rows[0]["blanks"] == ["Team10", "Team3", "Team8", "Team9"]
    assert rows[0]["matches"] == 4
    assert "blank team-slot" in note and "double team-slot" in note


def test_blank_double_gameweeks_says_so_when_the_season_is_even(monkeypatch):
    """Early in a season FPL's list is perfectly even, which is the
    CORRECT state -- the note must say exactly that rather than leaving an
    empty table the reader could mistake for missing data."""
    future = "2027-03-01T15:00:00Z"
    # A full even round per gameweek: all 10 teams exactly once (5 matches),
    # which is what FPL's published fixture list looks like before any
    # rearrangement.
    fx = _bd_fixtures([
        {"event": gw, "team_h": a, "team_a": b, "kickoff_time": future}
        for gw in range(30, 35)
        for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
    ])
    monkeypatch.setattr(shared, "_load_fixtures_df", lambda: fx)
    monkeypatch.setattr(shared, "_load_bootstrap", _bd_bootstrap)
    shared.blank_double_gameweeks.clear()

    rows, note = shared.blank_double_gameweeks(upcoming_only=True)

    assert rows == []
    assert "No blank or double gameweeks scheduled yet" in note
    assert "rearranged" in note, "the note must explain WHY none exist yet"


def test_blank_double_gameweeks_ignores_gameweeks_already_played(monkeypatch):
    """upcoming_only must drop a gameweek whose fixtures have already
    kicked off -- re-litigating a blank that already happened would push
    the reader toward a decision about a deadline that has passed."""
    past, future = "2026-08-01T15:00:00Z", "2027-03-01T15:00:00Z"
    fx = _bd_fixtures([
        # GW1 (played): Team1 doubles and Team3 blanks -- must be excluded.
        {"event": 1, "team_h": 1, "team_a": 2, "kickoff_time": past},
        {"event": 1, "team_h": 1, "team_a": 2, "kickoff_time": past},
        # GW30 (future): same shape -- must be kept.
        {"event": 30, "team_h": 1, "team_a": 2, "kickoff_time": future},
        {"event": 30, "team_h": 1, "team_a": 2, "kickoff_time": future},
        {"event": 30, "team_h": 4, "team_a": 5, "kickoff_time": future},
        {"event": 30, "team_h": 6, "team_a": 7, "kickoff_time": future},
    ])
    monkeypatch.setattr(shared, "_load_fixtures_df", lambda: fx)
    monkeypatch.setattr(shared, "_load_bootstrap", _bd_bootstrap)
    shared.blank_double_gameweeks.clear()

    rows, _ = shared.blank_double_gameweeks(upcoming_only=True)
    assert [r["gw"] for r in rows] == [30]

    # upcoming_only=False still reports the played gameweek (historical view).
    shared.blank_double_gameweeks.clear()
    all_rows, _ = shared.blank_double_gameweeks(upcoming_only=False)
    assert [r["gw"] for r in all_rows] == [1, 30]


def test_blank_double_gameweeks_honest_without_fixtures(monkeypatch):
    """Before the collector's first run there are no fixtures to count --
    an honest note, never a fabricated blank/double list."""
    import pandas as pd

    monkeypatch.setattr(shared, "_load_fixtures_df", pd.DataFrame)
    monkeypatch.setattr(shared, "_load_bootstrap", _bd_bootstrap)
    shared.blank_double_gameweeks.clear()

    rows, note = shared.blank_double_gameweeks()

    assert rows == []
    assert "No fixtures collected yet" in note


def test_fixtures_tab_renders_blank_double_section():
    """The blank/double strip must reach the Fixtures tab with its counting
    method stated (0 fixtures = blank, 2+ = double, counted from FPL's own
    gameweek field) and with whichever state the current fixture list is in:
    affected gameweeks listed, or the honest 'none scheduled yet' note that
    correctly describes an un-rearranged season."""
    shared.blank_double_gameweeks.clear()
    at = _run(HOME_PAGE)
    assert not at.exception, "\n".join(e.message for e in at.exception)
    headers = [h.value for h in at.subheader]
    assert any("Blank & double gameweeks" in h for h in headers), (
        "the blank/double strip never reached the Fixtures tab")

    captions = " ".join(c.value for c in at.caption)
    # The method is stated in every state -- the reader always sees what the
    # counts come from rather than a bare list of team names.
    assert "0 fixtures" in captions and "2+ fixtures" in captions
    assert "gameweek field" in captions

    drew_rows = "team-slot" in captions
    stated_even = "No blank or double gameweeks scheduled yet" in captions
    assert drew_rows or stated_even, (
        "neither the affected-gameweek note nor the 'none yet' note rendered")
