"""Offline tests for issues #10-#13: team lookup, mini-league rivals, weekly
brief archive, and the public model scorecard.

Everything runs without network: API calls are monkeypatched to fixture
snapshots (app/test_fixtures/*.json) or forced to fail so committed fallbacks
are exercised, exactly like a fresh CI checkout / Streamlit Cloud deploy.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import shared  # noqa: E402
from test_shared_live import _simulate_api_outage  # noqa: E402

FIXTURES = APP_DIR / "test_fixtures"
PAGES = APP_DIR / "pages"
TEAM_PAGE = PAGES / "2_Team_Lookup.py"
LEAGUE_PAGE = PAGES / "3_Mini_League.py"
BRIEF_PAGE = PAGES / "4_Weekly_Brief.py"
SCORECARD_PAGE = PAGES / "5_Scorecard.py"


def _load_bootstrap_fixture() -> dict:
    with open(APP_DIR.parent / "data" / "dashboard_bootstrap.json", encoding="utf-8") as f:
        return json.load(f)


def _team_fixture() -> dict:
    with open(FIXTURES / "team_lookup_snapshot.json", encoding="utf-8") as f:
        return json.load(f)


def _league_fixture() -> dict:
    with open(FIXTURES / "league_snapshot.json", encoding="utf-8") as f:
        return json.load(f)


def _fixture_predictions() -> pd.DataFrame:
    return pd.DataFrame(_team_fixture()["predictions"]).copy()


def _clear_caches():
    for name in (
        "fetch_team_lookup", "fetch_league_standings", "fetch_entry_picks_cached",
        "fetch_league_bundle", "model_predictions_for_gw", "load_brief_archive",
        "load_scorecard",
    ):
        fn = getattr(shared, name, None)
        if fn is not None and hasattr(fn, "clear"):
            fn.clear()


# ---------------------------------------------------------------------------
# #10 Team lookup
# ---------------------------------------------------------------------------
def test_team_lookup_builds_squad_with_model_xp_captain_and_bench():
    shared._load_bootstrap.clear()
    boot = _load_bootstrap_fixture()
    fixture = _team_fixture()
    predictions = _fixture_predictions()
    squad = shared.build_team_lookup_squad(fixture["picks"], boot, predictions)
    assert len(squad) == 15
    # Model xP is attached per player from the prediction fixture (not ep_next).
    assert squad["model_xp"].notna().all()
    assert (squad["xp_source"] == "Model xP").all()
    merged = predictions.set_index("player_id")
    for _, row in squad.head(5).iterrows():
        assert row["model_xp"] == pytest.approx(
            float(merged.loc[int(row["player_id"]), "predicted_points"]), abs=1e-6,
        )

    squad, rec = shared.recommend_team_lineup(squad)
    assert squad["recommended_starting_xi"].sum() == 11
    assert squad.loc[~squad["recommended_starting_xi"], "recommended_bench_order"].notna().all()
    assert rec["captain"] is not None and rec["vice"] is not None
    # Captain is the highest model-xP recommended starter, not a recorded captain guess.
    starters = squad[squad["recommended_starting_xi"]]
    assert rec["captain"]["model_xp"] == pytest.approx(starters["predicted_points"].max())
    assert [b["order"] for b in rec["bench_order"]] == [1, 2, 3, 4]
    assert rec["note"] is None


def test_team_lookup_transfer_suggestions_come_from_optimizer():
    shared._load_bootstrap.clear()
    boot = _load_bootstrap_fixture()
    fixture = _team_fixture()
    predictions = _fixture_predictions()
    squad = shared.build_team_lookup_squad(fixture["picks"], boot, predictions)
    squad, _ = shared.recommend_team_lineup(squad)
    result = shared.suggest_team_transfers(
        squad, predictions, boot, fixture["picks"], free_transfers=1,
    )
    assert "error" not in result
    assert result["transfers_in"] and result["transfers_out"]
    assert len(result["transfers_in"]) == len(result["transfers_out"])
    assert result["in_players"] and result["out_players"]
    assert result["net_points_gain"] > 0
    # Unlimited transfers path (Wildcard/Free Hit) also works.
    unlimited = shared.suggest_team_transfers(
        squad, predictions, boot, fixture["picks"], free_transfers=0,
        unlimited_transfers=True,
    )
    assert "error" not in unlimited and unlimited["unlimited_transfers"] is True


def test_fetch_team_lookup_handles_invalid_id_gracefully(monkeypatch):
    class FakeHTTPError(Exception):
        code = 404

    def _not_found(_entry_id):
        raise FakeHTTPError("404")

    monkeypatch.setattr(shared.fpl_api, "get_entry", _not_found)
    shared.fetch_team_lookup.clear()
    with pytest.raises(shared.TeamLookupError) as excinfo:
        shared.fetch_team_lookup(999999999, 14)
    assert "No FPL team exists with ID 999999999" in str(excinfo.value)

    # Non-numeric/session input is validated too, without touching the API.
    with pytest.raises(shared.TeamLookupError):
        shared.fetch_team_lookup("not-a-number", 14)

    # Picks not published yet (None) is also a readable error, not a crash.
    monkeypatch.setattr(shared.fpl_api, "get_entry", lambda _eid: {
        "id": 900001, "name": "Fixture FC", "player_first_name": "Test",
        "player_last_name": "Manager",
    })
    monkeypatch.setattr(shared.fpl_api, "get_entry_picks", lambda _eid, _gw: None)
    shared.fetch_team_lookup.clear()
    with pytest.raises(shared.TeamLookupError) as excinfo2:
        shared.fetch_team_lookup(900001, 14)
    assert "not published yet" in str(excinfo2.value)


def test_team_lookup_page_renders_offline_from_fixture_snapshot():
    fixture = _team_fixture()
    predictions = _fixture_predictions()
    _clear_caches()
    shared._load_bootstrap.clear()
    originals = _simulate_api_outage()
    try:
        shared.fpl_api.get_entry = lambda _eid: fixture["entry"]
        shared.fpl_api.get_entry_picks = lambda _eid, _gw: fixture["picks"]
        shared.model_predictions_for_gw = lambda gw=None: predictions.copy()

        at = AppTest.from_file(str(TEAM_PAGE), default_timeout=300)
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
        at.text_input(key="team_lookup_id_input").set_value("900001")
        at.selectbox(key="team_lookup_gw_input").set_value(fixture["gw"])
        at.button(key="load_team_lookup_btn").click()
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)

    markdown = " ".join(m.value for m in at.markdown)
    assert "Suggested captain" in markdown
    assert "Recommended bench order" in markdown
    assert "Squad — model xP per player" in markdown
    assert "Fixture FC" in " ".join(m.value for m in at.subheader) + " ".join(m.value for m in at.caption)
    captions = " ".join(c.value for c in at.caption)
    assert "session" in captions.lower()
    # Transfer suggestions rendered from the optimizer (metric or holding text).
    metrics = [m.label for m in at.metric]
    assert "Transfers suggested" in metrics or "No transfer clears" in " ".join(
        s.value for s in at.success
    )
    assert any("Player" in list(df.value.columns) for df in at.dataframe)


def test_team_lookup_page_rejects_invalid_id_without_crashing():
    shared._load_bootstrap.clear()
    originals = _simulate_api_outage()
    try:
        at = AppTest.from_file(str(TEAM_PAGE), default_timeout=300)
        at.run()
        at.text_input(key="team_lookup_id_input").set_value("abc")
        at.button(key="load_team_lookup_btn").click()
        at.run()
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)
    assert not at.exception, "\n".join(e.message for e in at.exception)
    assert any("positive whole number" in e.value for e in at.error)


# ---------------------------------------------------------------------------
# #12 Mini-league rivals
# ---------------------------------------------------------------------------
def test_league_analysis_computes_effective_ownership_and_threats():
    shared._load_bootstrap.clear()
    boot = _load_bootstrap_fixture()
    fixture = _league_fixture()
    predictions = _fixture_predictions()
    standings_payload = fixture["league_payload"]
    bundle = {
        "standings": {
            **standings_payload,
            "league_id": fixture["league_id"],
            "name": standings_payload["league"]["name"],
            "pages_fetched": 1,
            "has_more": False,
            "capped": False,
            "results": standings_payload["standings"]["results"],
        },
        "league_id": fixture["league_id"],
        "user_entry_id": fixture["user_entry_id"],
        "gw": fixture["gw"],
        "n_rivals_requested": fixture["n_rivals"],
        "rival_entries": [
            r for r in standings_payload["standings"]["results"]
            if int(r["entry"]) != fixture["user_entry_id"]
        ],
        "rival_picks": {
            int(k): v for k, v in fixture["entry_picks"].items()
            if int(k) != fixture["user_entry_id"]
        },
        "rival_failures": [],
        "user_picks": fixture["entry_picks"][str(fixture["user_entry_id"])],
    }
    analysis = shared.build_league_analysis(bundle, boot, predictions)
    assert analysis["n_rivals_loaded"] == 4
    assert analysis["n_managers_sampled"] == 5
    assert analysis["has_user_squad"] is True
    assert analysis["standings_capped"] is False
    assert any("Effective ownership is computed only over your squad" in n for n in analysis["notes"])
    # Threat flags: rival-owned/captained players not in the user's squad, with xP attached.
    assert analysis["threats"]
    for threat in analysis["threats"]:
        assert threat["is_threat"] is True
        assert threat["model_xp"] is not None
        assert threat["user_owned"] is False
        assert ("Rival captain" in threat["threat_flag"]) or ("High rival ownership" in threat["threat_flag"])
    # EO counts a captain double: a rival-captained player gets +1 extra share / 5 managers.
    captained = next(r for r in analysis["ownership"] if r["rival_captain_count"] > 0)
    expected_base = (captained["rival_owned_count"] + (1 if captained["user_owned"] else 0)) / 5 * 100
    assert captained["effective_ownership_pct"] == pytest.approx(expected_base + 1 / 5 * 100, abs=0.2)
    # Differentials are split into rival-owned (not user) and user-only, all with xP.
    assert analysis["rival_differentials"]
    assert all(r["user_owned"] is False and r["model_xp"] is not None
               for r in analysis["rival_differentials"])
    assert analysis["your_differentials"]
    assert all(r["user_owned"] is True and r["rival_owned_count"] == 0
               for r in analysis["your_differentials"])
    # Highest model xP players not in the user's squad are listed too.
    assert analysis["top_model_differentials"]
    assert all(r["user_owned"] is False for r in analysis["top_model_differentials"])


def test_large_league_standings_are_capped_with_honest_note(monkeypatch):
    pages_requested = []

    def _fake_standings(league_id, page=1):
        pages_requested.append(page)
        rows = [
            {"rank": (page - 1) * 50 + i, "entry": 1000 + (page - 1) * 50 + i,
             "entry_name": f"Team {i}", "player_name": "P", "event_total": 50, "total": 600}
            for i in range(1, 3)
        ]
        return {
            "league": {"id": league_id, "name": "Huge League", "entries": 5000},
            "standings": {"has_next": True, "page": page, "results": rows},
        }

    monkeypatch.setattr(shared.fpl_api, "get_league_standings", _fake_standings)
    shared.fetch_league_standings.clear()
    result = shared.fetch_league_standings(555555)
    assert result["pages_fetched"] == shared.LEAGUE_MAX_STANDINGS_PAGES
    assert result["capped"] is True and result["has_more"] is True
    assert len(pages_requested) == shared.LEAGUE_MAX_STANDINGS_PAGES

    # And the analysis surfaces a readable cap/sample note instead of hiding it.
    bundle = {
        "standings": result, "league_id": 555555, "user_entry_id": None,
        "gw": 14, "n_rivals_requested": 5, "rival_entries": [],
        "rival_picks": {}, "rival_failures": [], "user_picks": None,
    }
    analysis = shared.build_league_analysis(bundle, _load_bootstrap_fixture(), _fixture_predictions())
    assert analysis["standings_capped"] is True
    assert any("Large league: standings capped" in n for n in analysis["notes"])
    assert any("not the full league" in n for n in analysis["notes"])
    assert any("Your squad was not loaded" in n for n in analysis["notes"])


def test_mini_league_page_renders_offline_from_fixture():
    fixture = _league_fixture()
    predictions = _fixture_predictions()
    _clear_caches()
    shared._load_bootstrap.clear()
    originals = _simulate_api_outage()
    try:
        shared.fpl_api.get_league_standings = (
            lambda league_id, page=1: fixture["league_payload"] if page == 1 else {}
        )
        shared.fpl_api.get_entry_picks = (
            lambda entry_id, gw: fixture["entry_picks"].get(str(int(entry_id)))
        )
        shared.model_predictions_for_gw = lambda gw=None: predictions.copy()

        at = AppTest.from_file(str(LEAGUE_PAGE), default_timeout=300)
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
        at.text_input(key="league_lookup_id_input").set_value(str(fixture["league_id"]))
        at.text_input(key="league_lookup_team_input").set_value(str(fixture["user_entry_id"]))
        at.selectbox(key="league_lookup_gw_input").set_value(fixture["gw"])
        at.number_input(key="league_lookup_n_input").set_value(fixture["n_rivals"])
        at.button(key="load_league_btn").click()
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)

    captions = " ".join(c.value for c in at.caption)
    assert "Effective ownership is computed only over your squad + these 4 sampled rival(s)" in captions
    assert "not the full league" in captions
    markdown = " ".join(m.value for m in at.markdown)
    assert "Rival threat flags" in markdown
    assert "Differentials vs your squad" in markdown
    assert "Fixture Mini-League" in " ".join(s.value for s in at.subheader)
    assert at.dataframe, "league page rendered no tables"


# ---------------------------------------------------------------------------
# #11 Weekly brief archive
# ---------------------------------------------------------------------------
def test_brief_page_renders_committed_archive_offline():
    _clear_caches()
    originals = _simulate_api_outage()
    try:
        at = AppTest.from_file(str(BRIEF_PAGE), default_timeout=300)
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)
    markdown = " ".join(m.value for m in at.markdown)
    assert "Weekly Gameweek Brief" in markdown
    for section in ("Captaincy", "Fixture swings", "Price risers and fallers", "Chip timing"):
        assert section in markdown, f"brief page missing section {section}"
    assert any("committed file" in c.value for c in at.caption)


# ---------------------------------------------------------------------------
# #13 Public scorecard
# ---------------------------------------------------------------------------
def test_scorecard_page_renders_offline_with_backtest_and_live_separation():
    _clear_caches()
    originals = _simulate_api_outage()
    try:
        at = AppTest.from_file(str(SCORECARD_PAGE), default_timeout=300)
        at.run()
        assert not at.exception, "\n".join(e.message for e in at.exception)
    finally:
        for name, fn in originals.items():
            setattr(shared.fpl_api, name, fn)
    headers = " ".join(h.value for h in at.subheader)
    assert "Backtest" in headers
    assert "Live track record" in headers
    # Metric labels are not unique across sections ("Model MAE" is both the
    # backtest tile and the live rolling tile), so collect values per label.
    by_label = {}
    for m in at.metric:
        by_label.setdefault(m.label, []).append(m.value)
    assert "0.960" in by_label.get("Model MAE", [])
    assert by_label.get("Naive baseline MAE") == ["1.052"]
    assert "1.070" in by_label.get("FPL xP MAE", [])
    assert by_label.get("Sample size (n rows)") == ["29,757"]
    # The committed scorecard now has GW18 scored (the collector commits the
    # regenerated scorecard.json, #28), so the live section renders its
    # scored branch -- per-gameweek results + rolling MAE -- instead of the
    # pre-scoring empty state. Assert on presence/shape, not exact MAE
    # values, which change as later gameweeks score.
    assert int(by_label["Live gameweeks scored"][0]) >= 1
    assert "Per-gameweek live results" in headers
    assert "Rolling MAE" in headers
    assert "Honesty rules" in headers
    markdown = " ".join(m.value for m in at.markdown)
    assert "never overwritten or retro-fitted" in markdown
    # Walk-forward section + trend chart (Muse #18) render alongside it.
    assert "Walk-forward evaluation" in headers
    assert "Walk-forward per-gameweek MAE trend" in markdown
