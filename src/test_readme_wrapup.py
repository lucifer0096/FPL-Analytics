"""Guard tests for the README wrap-up (Muse issue #26)."""

import os

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _readme() -> str:
    with open(os.path.join(PROJECT_DIR, "README.md"), encoding="utf-8") as f:
        return f.read()


def test_readme_documents_trialgate_external_evaluation():
    text = _readme()
    assert "Dev Garg" in text
    assert "github.com/gargdev07/trialgate" in text
    assert "trialgate_export.csv" in text
    assert "trialgate_export_two_stage.csv" in text
    # TrialGate reproduction figures: pooled + participation subgroup split.
    assert "1.1685" in text and "1.2347" in text
    assert "1.9756" in text and "0.4702" in text


def test_readme_documents_conformal_intervals_and_roadmap_issue_links():
    text = _readme()
    assert "conformal" in text
    assert "walk-forward conformal" in text
    for n in ("20", "21", "22"):
        assert f"issues/{n})" in text


def test_readme_labels_evaluations_separately():
    text = _readme()
    assert "never conflated" in text
