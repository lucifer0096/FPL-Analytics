"""Guard tests for the append-only experiment log (Muse issue #24)."""

import os

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _log_text() -> str:
    with open(os.path.join(PROJECT_DIR, "docs", "EXPERIMENT_LOG.md"), encoding="utf-8") as f:
        return f.read()


def test_experiment_log_covers_past_variants_and_decisions():
    text = _log_text()
    for entry in ("E0", "E1", "E2", "E3", "E4", "W1"):
        assert f"## {entry}" in text, entry
    assert "1.1685" in text  # W1 walk-forward pooled MAE
    assert "Data-blocked" in text


def test_two_stage_entry_is_preregistered():
    text = _log_text()
    assert "## E5" in text
    assert "pre-registered" in text
    assert "Decision rule (fixed before running)" in text


def test_readme_links_experiment_log():
    with open(os.path.join(PROJECT_DIR, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "docs/EXPERIMENT_LOG.md" in readme
