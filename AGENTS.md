# FPL Analytics — agent instructions

Fantasy Premier League expected-points model, squad optimizer, and Streamlit dashboard on the free public FPL API.

## Layout
- `src/collector/` — live API ingestion (`snapshot.py`), dashboard fallbacks
- `src/model/` — leak-free features, LightGBM prediction, chips/optimizer (`load_live.py`, `load_historical.py`, `predict.py`, `chips.py`, `optimizer.py`)
- `src/llm/` — Ollama/OpenRouter clients
- `app/` — Streamlit dashboard (`app.py`, `pages/`); must render fully offline from committed `data/dashboard_*` fallbacks
- `docs/` — COLLECTOR.md, MODELING.md, DASHBOARD.md, KNOWN-ISSUES.md

## Commands
```bash
pip install -r requirements.txt        # exact tested pins (Python 3.12+, 3.14 matches CI)
streamlit run app/app.py
python src/collector/snapshot.py       # --check-only | --bootstrap-only | --force
pytest -q                              # offline suite (~10s, default excludes live tests)
pytest -m live                         # live FPL-API checks (network)
ruff check app src
```

## Rules
- Live FPL API is the source of truth. vaastav's archive is ONLY a 2016-17→2025-26 historical bootstrap (live API empties per-gameweek history after season end). No vaastav dependency for 2026-27 onward.
- Features must be leak-free (no same-gameweek information in predictors).
- `requirements.txt` is generated — edit `requirements.in` and re-resolve, never hand-edit pins.
- Never hardcode/commit secrets or a manager ID (`FPL_ENTRY_ID` is optional env).
- Verify behaviour changes with `pytest -q` + `ruff check app src` (or `/check`).

## OpenCode setup in this repo
- `.opencode/agents/sports-analyst.md` — FPL specialist (primary or subagent)
- `.opencode/commands/check.md` — `/check` runs offline tests + lint
- Global agents also apply: `scout`, `reviewer`, `job-hunter`
