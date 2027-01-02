# FPL Analytics

[![CI](https://github.com/lucifer0096/FPL-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/lucifer0096/FPL-Analytics/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-live%20dashboard-FF4B4B)](https://fpl-analytics-dashboard.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Fantasy Premier League expected-points (xP) model, squad/transfer/chip
optimizers, and a live Streamlit dashboard** — built by Rahul Bhaskaran
(Auckland, NZ), data/business analyst.

- **Live:** [fpl-analytics-dashboard.streamlit.app](https://fpl-analytics-dashboard.streamlit.app/) · [manager history page](https://lucifer0096.github.io/FPL-Analytics/my-fpl-history.html)
- **Result:** LightGBM xP model, **MAE 0.960 vs 1.052 naive baseline** and
  FPL's own xP at 1.070 (rolling chronological split, leak-free features).
- **Data:** own collector snapshots the free public FPL API each gameweek
  (261k+ player-gameweek rows, 11 seasons); historical seasons bootstrapped
  from the vaastav archive — see provenance note below.
- **Stack:** Python, pandas, LightGBM, PuLP (optimizers), Streamlit,
  GitHub Actions (scheduled collection + CI), pytest, ruff.
- **Skills demonstrated:** API ingestion pipelines, leak-free feature
  engineering, gradient-boosting modelling with honest baselines,
  constrained optimization, dashboard product design, offline render
  testing, exact-pinned reproducible deploys.
- **Engineering:** offline dashboard render tests in CI, live-API tests
  behind a marker, documented known-issues log.

## About / data provenance

A Fantasy Premier League expected-points model, squad optimizer, and dashboard, built on the free public FPL API. **FPL's own live API is this project's actual basis, not vaastav's archive** — vaastav/Fantasy-Premier-League is used ONLY as a historical bootstrap for 2016-17 through 2025-26, because that's the one thing the live API genuinely cannot provide: verified directly against the API that once a season ends, `element-summary`'s per-gameweek `history` empties out and `history_past` only ever returns SEASON-TOTAL aggregates (total_points, minutes, etc. summed for the whole season) — there is no way, official or otherwise, to pull old seasons' gameweek-by-gameweek data from FPL itself, so a third-party archive is the only source for that window. Every season from 2026-27 onward is captured entirely by this project's own [collector](#running-the-collector) as it happens, straight from the live API, with no vaastav dependency at all — and it captures MORE than vaastav's schema ever could: fields like `in_dreamteam`, `defensive_contribution` (part of FPL's 2025-26 scoring overhaul), `starts`, and real `expected_goals`/`expected_assists` that vaastav's CSVs simply don't carry for any season (see `load_live.py`).

**[Open the live dashboard →](https://fpl-analytics-dashboard.streamlit.app/)**

**[View the manager history page →](https://lucifer0096.github.io/FPL-Analytics/my-fpl-history.html)**

## Quickstart

```bash
pip install -r requirements.txt   # exact tested pins — Python 3.12+ (3.14 matches CI and Streamlit Cloud)

streamlit run app/app.py          # dashboard; also runs fully offline via the committed data/dashboard_* fallbacks

python src/collector/snapshot.py  # refresh data from the live FPL API (--check-only / --bootstrap-only / --force)
export FPL_ENTRY_ID=<your-entry-id>       # optional: also snapshot your own team's history, picks and leagues

pytest -q                         # deterministic tests + offline dashboard render tests (~10s, no network)
pytest -m live                    # live FPL-API checks (needs network)
ruff check app src                # lint — the same rule set CI gates on
```

The dashboard is [deployed on Streamlit Community Cloud](https://fpl-analytics-dashboard.streamlit.app/) and the manager-history page runs on GitHub Pages (see [Manager History](#manager-history)). Dependency layout: `requirements.txt` holds the exact pins everything installs, `requirements.in` the ranges to re-resolve from, `requirements-dev.txt` dev-only tools.

## Status

**Stage 1 (done): data collector.** A lightweight client for the official FPL API (`bootstrap-static`, `element-summary`, `fixtures`, `entry`) that snapshots each gameweek's data to disk as the season progresses, since the live API only exposes current state, not history. Runs dynamically via GitHub Actions — see [Automated collection](docs/COLLECTOR.md#automated-collection).

**Stage 2 (done): expected-points (xP) model.** 261,489 player-gameweek rows across 11 tracked seasons (2016-17 to 2026-27, the in-progress one collected live), with rolling form, availability, team form, fixture difficulty, and new-player-baseline features, and a trained/validated LightGBM model. See [Historical Training Data](#historical-training-data), [Feature Engineering](#feature-engineering), and [Model Training](#model-training) below.

**Stage 3 (done): squad optimizer.** Squad builder, transfer optimizer, and chip-timing advisor, all encoding FPL's real rules (verified against the live API, not assumed) and tested against real historical data. See [Squad Optimizer](#squad-optimizer) below.

**Stage 4 (done): dashboard.** A multi-page Streamlit app: a Home page for the manager's real, live 2026-27 squad/points/league standings, plus Historical & Model, Team Lookup, Mini-League Rivals, Weekly Brief, and Model Scorecard pages. See [Dashboard](#dashboard) below.

**Stage 5 (in progress): live season.** The 2026-27 season started 21 Aug 2026 — the collector now captures real gameweek data as it happens (see the `_latest_live_gw` fix in [Dashboard](#dashboard) below), and the Home page shows the manager's actual squad/points/transfers/league standings rather than a demo.

Planned next: extend the chip planner to a fuller multi-gameweek window and per-GW uncertainty bands; the chip planner now estimates the expected points gain of the best squad versus your squad for each upcoming GW (real `ep_next` for the first upcoming GW, leak-free model projections for later GWs). (The xP model now retrains on a rolling split instead: validation is the most recent completed season and the season in progress is the untouched holdout, so each completed season joins training automatically.)

The live-season training boundary is now future-safe: feature engineering accepts newly collected `YYYY-YY` seasons, while validation training uses only seasons before the configured validation season. Later live seasons remain available for a deliberately separate forward-training decision rather than silently contaminating the historical validation result.

## Project Structure

```text
FPL-Analytics/
├── src/
│   ├── collector/
│   │   ├── fpl_api.py         # Thin client for the FPL API endpoints
│   │   ├── snapshot.py        # Snapshots current season data to data/raw/
│   │   ├── refresh_dashboard_fallbacks.py  # Regenerates committed data/dashboard_* fallbacks
│   │   └── test_snapshot.py   # Collector checks
│   └── model/
│       ├── load_historical.py # Loads/unifies 10 seasons of vaastav data (2016-17-2025-26) + appends this project's own collected 2026-27+ data
│       ├── load_live.py       # Loads this project's OWN collector snapshots -- preserves FPL-only fields (in_dreamteam, defensive_contribution, xG/xA, starts) vaastav's data never has, for any season
│       ├── features.py        # Rolling form, availability, team form, fixture difficulty
│       ├── train.py           # Chronological train/validation split, LightGBM model
│       ├── predict.py         # Inference: predicted_points for dashboard/optimizer
│       ├── optimizer.py       # Squad builder + transfer optimizer (PuLP)
│       ├── chips.py           # Chip-timing advisor (Bench Boost/Triple Captain/Free Hit/Wildcard)
│       ├── test_optimizer.py  # Squad/transfer optimizer checks against real data
│       ├── test_chips.py      # Chip advisor checks against real historical data
│       └── test_boundaries.py # Boundary/edge-case checks
├── data/
│   ├── raw/                # Gitignored — raw API snapshots, regenerate anytime
│   ├── dashboard_*.json/csv # Committed deploy fallbacks (bootstrap, fixtures, entry, squad, leagues)
│   ├── briefs/             # Committed per-gameweek markdown briefs (archive, browsed by the dashboard)
│   ├── scorecard/          # Committed public model scorecard (pre-deadline live track record)
│   ├── gw_ledger/          # Per-season gameweek ledger CSVs
│   └── processed/          # historical_gw.parquet + features.parquet committed for deploy; rest gitignored
├── app/
│   ├── app.py              # Streamlit dashboard, Home page -- live squad, transfers, chips, league tracker
│   ├── shared.py           # Data-loading/pool-building/pitch-rendering helpers shared by every page
│   ├── test_shared_live.py # Live-sync checks against real FPL data (see Automated Collection)
│   ├── test_app_offline.py # Offline dashboard render tests via AppTest — no network needed (see Known Issues)
│   └── pages/
│       ├── 1_Historical_and_Model.py  # Demo Squad Builder modes, model metrics, past seasons
│       ├── 2_Team_Lookup.py           # Public team-ID lookup: real squad + xP + captain/bench + transfer suggestions
│       ├── 3_Mini_League.py           # Mini-league standings, rival squads, EO/differentials and threat flags
│       ├── 4_Weekly_Brief.py          # Archive browser for the committed per-gameweek briefs
│       └── 5_Scorecard.py             # Public live model scorecard (pre-deadline) vs backtest
├── docs/
│   ├── my-fpl-history.html # Manager history page, served via GitHub Pages
│   ├── COLLECTOR.md        # Deep-dive: every file the collector writes, scheduling, automation, live vs fallback data
│   ├── MODELING.md         # Deep-dive: training data, feature engineering, model training, optimizer internals
│   ├── DASHBOARD.md        # Deep-dive: tab-by-tab dashboard documentation and design rationale
│   └── KNOWN-ISSUES.md     # Deep-dive: dated investigation log of bugs found and fixed
├── notebooks/               # Placeholder (.gitkeep) — EDA lives in docs/ + src/
├── models/                  # metrics.json + committed single-stage model; other artifacts gitignored
├── requirements.in          # Top-level dependency ranges (source of truth for re-pinning)
├── requirements.txt         # Exact tested pins — what CI, the collector and Streamlit Cloud install
├── requirements-dev.txt     # Dev-only tools (ruff); never part of the deploy
├── pytest.ini               # Test discovery; live-API tests excluded from the default run
├── ruff.toml                # Pinned lint rules for `ruff check app src`
├── .gitattributes           # LF line endings for every text file (no CRLF drift)
├── AGENTS.md                # Agent/contributor instructions and project rules
├── LICENSE                  # MIT
└── .github/                 # CI + scheduled collector workflows, Dependabot
```

## Data Sources

- **Official FPL API** (free, public, no auth): `bootstrap-static` for all players/teams, `element-summary/{id}` for per-gameweek player history, `fixtures` for the season schedule, `entry/{id}` for a manager's team/history/picks.
- **Historical seasons (2016-17 to 2025-26)**: sourced from the vaastav dataset (a local clone of `vaastav/Fantasy-Premier-League` — not a fork, and not part of this repo) for model training, since the FPL API itself only exposes the current season's gameweek-by-gameweek data. 2026-27 is captured by this project's own collector as it happens (see `src/model/load_live.py`), starting from the season's first gameweek.

## Running the Collector

`pip install -r requirements.txt`, optionally `export FPL_ENTRY_ID=...`, then `python src/collector/snapshot.py`. Full documentation — every file it writes, dynamic `--check-only` scheduling, the 30-minute GitHub Actions automation, and what is genuinely live vs. batch-refreshed: **[docs/COLLECTOR.md](docs/COLLECTOR.md#running-the-collector)**.

## Historical Training Data

The 10 vaastav seasons unified with this project's own live 2026-27+ gameweeks, and the five silent data-quality bugs fixed along the way: **[docs/MODELING.md](docs/MODELING.md#historical-training-data)**.

## Feature Engineering

Rolling form, availability, team form, fixture difficulty and new-player-baseline features — built leak-free, and verified that way: **[docs/MODELING.md](docs/MODELING.md#feature-engineering)**.

## Model Training

LightGBM on a rolling chronological split (2025-26 validation, 2026-27 untouched as the final holdout), single- vs two-stage architectures, leak-free baselines. Current result: **MAE 0.960 vs 1.052 for the naive baseline, against FPL's own xP at 1.070** — the remaining gap is a data problem, not a modeling one: **[docs/MODELING.md](docs/MODELING.md#model-training)**. Every model variant since — hypothesis, protocol, result, ship/no-ship decision, pre-registered before running — is recorded in the **[experiment log](docs/EXPERIMENT_LOG.md)**.

Every evaluation output is labelled and never conflated: the 2025-26 chronological
backtest, the 2026-27 GW1-16 walk-forward, the walk-forward conformal
calibration (GW1-16, target 80% coverage verified within ±3 points), and live
calibration/drift on auto-scored GW18+ snapshots. See
[TrialGate External Evaluation](#trialgate-external-evaluation) below and the
[Model Scorecard](#dashboard) dashboard.

## TrialGate External Evaluation

Independent reproduction by [Dev Garg's TrialGate framework](https://github.com/gargdev07/trialgate),
which rebuilt the walk-forward GW1-16 evaluation row-for-row from the
committed export [data/exports/trialgate/trialgate_export.csv](data/exports/trialgate/trialgate_export.csv)
— all 16 per-Gameweek figures match:

- Pooled MAE: model 1.1685 vs naive 1.2347 (n=10,636).
- Participation subgroup finding: played (n=4,936) model 1.9756 vs naive
  2.2756 (model better); did-not-play (n=5,700) model 0.4702 vs naive
  0.3341 (model worse).

Two exports are committed: the single-stage
[trialgate_export.csv](data/exports/trialgate/trialgate_export.csv) and the
two-stage [trialgate_export_two_stage.csv](data/exports/trialgate/trialgate_export_two_stage.csv)
(two-stage no-ship, see the experiment log).

All per-variant hypotheses, protocols and ship/no-ship decisions are recorded
in the [experiment log](docs/EXPERIMENT_LOG.md).

## Squad Optimizer

FPL's real rules (verified against the live API, not assumed), the PuLP squad builder, the per-transfer-gated transfer optimizer, and the chip advisor — each verified against real data: **[docs/MODELING.md](docs/MODELING.md#squad-optimizer)**.

## Dashboard

Multi-page Streamlit app — **`streamlit run app/app.py`**, or open the **[live deployment →](https://fpl-analytics-dashboard.streamlit.app/)**.

- **Home (live, current season)** — 8 tabs: My Squad (your real picks + live points), Transfers (gated optimizer, real free-transfer tracking, injury flags, differentials), Chip Advisor (real chip availability; chip planner: expected gain per upcoming GW from real ep_next for the first upcoming GW and leak-free model projections for later GWs, best window with assumptions), League Tracker (real private-league standings), Price Changes (risers/fallers + tonight's projections + a price predictor from transfer velocity with backtest hit rates), PL Table, Season Insights (incl. an xG "due a goal" table — expected vs actual returns), Fixtures & Results (incl. blank & double gameweek detection). Every number is live-first from FPL's API with a 60s cache, falling back to the committed files only if the API is unreachable.
- **Historical & Model** — completed-season insights, Team of the Season, Model Performance (live from `models/metrics.json`), Past Seasons (live from the collector's saved history).
- **Team Lookup** — enter any public FPL team ID to load that manager's real squad with model xP (with an 80% xP interval from the walk-forward conformal calibration shown alongside the point estimate), a recommended captain/bench order, and transfer suggestions from the existing optimizer. Read-only via the public FPL API; the team ID stays only in the browser session (nothing is written to disk).
- **Mini-League Rivals** — enter a classic mini-league ID (and optionally your own team ID, or reuse the Team Lookup ID) to see standings, rival squads for the top rivals, effective ownership vs your squad with model xP attached, and rival threat flags. Analysis is computed only over squads actually fetched; large leagues are capped/sampled with an explicit note. Read-only, session-only IDs.
- **Weekly Brief** — browses the committed per-gameweek brief archive (`data/briefs/{season}/gw{gw}.md`). Each brief is generated from the xP model and collector data (captaincy, fixture swings, price risers/fallers, chip-timing note, and an xP 80% interval column from the walk-forward conformal quantiles) and is fully offline from committed files.
- **Model Scorecard** — public, running track record: per-gameweek and rolling/season-to-date MAE for the model vs the naive baseline vs FPL's own xP. Live rows come only from immutable snapshots captured before each gameweek's deadline and scored against the completed ledger (never retro-fitted); the 2025-26 chronological validation is shown separately as a labelled backtest. A walk-forward evaluation of the 2026-27 season (GW1-16, expanding-window retraining per GW, leakage-checked) is stored in `data/scorecard/walkforward_2026-27.json`, and pre-deadline snapshots for GW18 (scored: season-to-date MAE 1.197 vs naive 1.256 across 691 matched player-gameweeks) and GW19 (pending its completed ledger result) have been captured. A walk-forward-calibrated P(starts) availability display (bucket reliability in Methods; display only, never feeds xP) is shown on the decision screen. A walk-forward conformal block (80% intervals, target coverage verified within ±3 points of the 80% target) is embedded in the scorecard, and the live section shows live calibration (pooled mean predicted vs actual over scored snapshots) and drift status; each block is labelled `walk_forward_calibration` or `live`, and backtest, walk-forward and live results are never conflated. The Home hero proof strip headlines the rolling 5-gameweek live MAE (vs naive) once five gameweeks are scored, with the season live MAE alongside it; a completed gameweek with no pre-deadline snapshot is flagged as missed on the Scorecard page and in the proof strip (snapshots are never backfilled, so the gap is permanent). The scheduled collector also commits the regenerated `data/scorecard/scorecard.json`, so the deployed dashboard's copy stays current.

Tab-by-tab/detail notes and design rationale: **[docs/DASHBOARD.md](docs/DASHBOARD.md#dashboard)**.

## Known Issues Found & Fixed

The investigation log — 15+ real bugs found and fixed with direct evidence (stale live data, silent data corruption, deploy-time crashes, UX gaps), each with how it was caught and the permanent regression guard left behind: **[docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md#known-issues-found--fixed)**.

## Manager History

**[Live page](https://lucifer0096.github.io/FPL-Analytics/my-fpl-history.html)** — a static page charting one manager's points and overall rank across all 10 tracked seasons (2016/17–2025/26), pulled from `entry/{id}/history`. Source: [`docs/my-fpl-history.html`](docs/my-fpl-history.html). The same data is also shown inline in the [Dashboard](#dashboard)'s Manager History tab. Both are hardcoded from a point-in-time snapshot rather than fetched live — see Future Improvements for reading directly from the collector's saved history instead.

## Future Improvements

Open items only — completed work is listed separately below so this section reads as the actual roadmap.

- The remaining gap to FPL's xP is concentrated in non-playing rows (see Model Training) — likely needs a real availability/team-news signal (injury status, press-conference reports, starting-XI news close to the deadline) rather than more historical-stats feature engineering, since that gap doesn't look like a modeling problem.
- Try adding `value` (price) as a feature and tuning LightGBM's hyperparameters on the played-only subset, where the model is already closer to FPL's baseline.
- Consider a secondary model or extra features using xG/xA for 2022-23 onward once the core model is validated, since that signal is only available for a third of the training window.
- Run the model against the 2026-27 final holdout only once no further tuning decisions remain, to get an honest read on generalization.
- Historical-mode Squad Builder/Transfers/Chip Advisor now score players with the trained single-stage xP model (incorporates `fixture_difficulty`, team/opponent form, recent minutes — see Model Training), not a rolling average. Pre-season/manual-entry mode still uses last season's closing rolling-5 form, deliberately NOT run through the model, since there's no genuine 2026-27 fixture list yet to supply `fixture_difficulty` from (see `preseason_pool()`'s docstring) — feeding it a fabricated fixture input would look like a real prediction while not being one. Once the 2026-27 season starts and the collector has real per-gameweek fixtures, wire the model into pre-season/manual mode too.
- Cross-league prior-season stats for the pre-season mode's ~270 zero-prediction players (new signings, promoted-team players). Researched, not just assumed unavailable: FPL's API has no prior-club/league field at all; StatsBomb's free open data has no Championship coverage and nothing recent for other leagues; FBref actively blocks automated access via a Cloudflare bot-challenge (including `robots.txt`), so it's not a source to scrape against. Would need a registered API key (e.g. football-data.org) with unverified free-tier depth for player-level stats, not just match results — needs a human to create that account before this is buildable.
- Build a real multi-gameweek lookahead for Wildcard timing — the current chip advisor explicitly flags its Wildcard suggestion as a weaker single-gameweek-gap signal, not the multi-week strategic value a permanent squad change actually unlocks.
- **Partially done:** the dashboard's Manager History tab now reads live from the collector's saved entry history (both past-season totals and 2026-27's own gameweek-by-gameweek progress) instead of a hardcoded table — see Dashboard above. `docs/my-fpl-history.html` still carries its own hardcoded copy, since it's statically hosted on GitHub Pages and can't run this project's Python collector; would need a small build step (e.g. a GitHub Action that regenerates the static page's embedded data from the collector's output on each run) to close that gap too.
- Once there's a processed, league-wide dataset (no personal data), commit it back to the repo each run like NZ-Jobs-Dashboard's sync workflow does, rather than only uploading artifacts.
- Split `app/app.py` (1,200+ lines of tab renderers) into per-tab modules, and add `ruff format` as a CI step — deliberately not started: reformatting the whole tree in the same pass as functional changes would bury the latter in churn, so lint (correctness rules only) is what's enforced today.
- Once the model and dashboard are solid, port a clean version of this project into the main [data-portfolio](https://github.com/lucifer0096/data-portfolio) repo.

### Recently completed

- cross-checking the dashboard's squads against FPL's own published "Dream Team". `load_live.py` preserves `in_dreamteam` (and `defensive_contribution`, `starts`, real `expected_goals`/`expected_assists`) for every 2026-27+ gameweek this project's collector captures, and `build_live_squad_df()` now attaches `in_dreamteam` to My Squad's own real pitch cards — a real ✓ badge (see Dashboard above). Remaining: consider retraining the xP model with `defensive_contribution`/FPL's own xG/xA as added features once enough live gameweeks exist to make that worthwhile (a handful of gameweeks isn't enough signal to retrain on yet).
- track chip availability across a season — `chip_usage_status()` shows real Wildcard/Free Hit/Bench Boost/Triple Captain usage on Chip Advisor, straight from FPL's own entry history (see Dashboard above). Free-transfer availability was already tracked (`calculate_free_transfers()`); Transfers now also shows real transfers-made-this-gameweek alongside it.
- the dashboard is deployed on Streamlit Community Cloud as a live link, not just run locally.
- deployment dependencies can no longer drift — `requirements.txt` used to be unpinned ranges (`pandas>=2.0` etc.), so the Streamlit Cloud deploy could resolve newer majors than CI's separately-pinned file ever tested. Both now install the same exact pins (`requirements.in` holds the ranges for the next re-resolve; the old `requirements.lock` was folded in as redundant duplication), with a weekly Dependabot job (`.github/dependabot.yml`) opening PRs against both the Python pins and the workflows' `actions/*` versions instead of letting them age silently.
- the dashboard itself is under test in CI — `app/test_app_offline.py` renders the Home page (all 8 tabs), clicks the Transfers solve through both the gated and unlimited paths, and renders the Historical page via Streamlit's `AppTest`, all with every live FPL call forced to fail and `data/raw/` absent — the exact fresh-checkout/deploy condition. This is the test that would have caught the Transfers `KeyError: 'sell_price'` (see Known Issues) before it shipped. A companion static check pins `shared.py`'s import contract, because a lint autofix that deletes an "unused" name there (only `app.py` imports it *through* shared) surfaces merely as an `ImportError` at startup.
- `pytest.ini` gives a bare `pytest -q` one consistent meaning — `testpaths = src app` (previously `test_optimizer.py`/`test_chips.py` silently collected zero tests and were only ever run as scripts), plus `-m "not live"` by default, with everything that talks to FPL's real API marked `live` for explicit `pytest -m live` runs.
- `ruff check app src` gates every push (rule set pinned in `ruff.toml` so local and CI agree) — first run found two dead result-variables (one in the transfer optimizer's gating loop), five ambiguous `l` names, and 45 unused-import/placeholder-f-string findings across the tree.
- `.gitattributes` forces LF line endings — this checkout lives on a Windows mount where editors default to CRLF, so git had been storing CRLF bytes verbatim: every tracked file showed as permanently modified and any commit became a whole-file diff.
- CI skips pushes touching only `data/**`/`models/**` — the collector commits fallback refreshes to `main` every 30 minutes, and each was queueing a full test run that exercised no code.
- replaced all 26 deprecated `st.dataframe(..., use_container_width=True)` calls with the documented equivalent `width="stretch"` (also `st.dataframe`'s default), clearing the deprecation warnings every page render emitted on Streamlit ≥1.63.
- a full FPL-enthusiast UI pass over the Home page, all CSS-only and both-theme/reduced-motion safe — styled deadline decision bar (pulsing LIVE pill while a gameweek runs), transfer proposal cards (OUT → IN with a per-pair xP-delta badge, Free/Hit/Unlimited state chips and next-3 fixture difficulty chips), real +/- deltas on My Squad's headline metrics (GW points vs FPL's real all-managers average; overall-rank places moved), glassy chip-availability cards, a League Tracker **Move since last GW** column (FPL's own `last_rank`, 🥇🥈🥉 medals, your-rank delta), value bars + medals on every Season Insights leaderboard (pure-CSS `Styler.bar`, no new dependency), and "✓ n of yours" pills on Fixtures & Results. The offline AppTest suite pins the proposal cards and fixture pills to real element markup rather than the injected CSS class names, so a silently-omitted widget fails CI instead of passing on a substring match. See Dashboard above.
- the model-variant backlog from the experiment log is also tracked as GitHub issues: [#20](https://github.com/lucifer0096/FPL-Analytics/issues/20) (two-stage model), [#21](https://github.com/lucifer0096/FPL-Analytics/issues/21) (conformal intervals), [#22](https://github.com/lucifer0096/FPL-Analytics/issues/22) (live calibration + drift monitoring) — each with its pre-registered protocol and ship/no-ship decision in the [experiment log](docs/EXPERIMENT_LOG.md).

## Credits / Inspiration

Some roadmap items were inspired by a project shared on
[AI Lounge](https://ai.lounge.ai) (reviewed Dec 2026). Inspiration for
planned features only — no code was copied.

- [Dev Garg's TrialGate](https://github.com/gargdev07/trialgate) — independent
  evaluation-integrity framework; independently reproduced the walk-forward
  GW1-16 figures row-for-row from the committed export, including all 16
  per-Gameweek figures and the participation subgroup split. Inspiration for
  the evaluation protocol/export format only.
- Elio Liberatore — uncertainty-first display feedback; intervals are shown
  alongside the point estimate in the Team Lookup, squad tables and the
  Weekly Brief, not buried.
- [fpl-gameweek-brief](https://ai.lounge.ai/p/an-fpl-brief-built-around-your-own-squad-and-your-mini-dec-14-2026)
  by Suman Reddy — personalized gameweek brief from your team ID, mini-league
  rival-threat flags, and a weekly model scorecard. The team-ID squad view,
  weekly brief, rival differentials and public scorecard in this project were
  inspired by that framing (implemented here with this repo's own model/data).
