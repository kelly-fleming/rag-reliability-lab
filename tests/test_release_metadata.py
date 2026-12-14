"""Static release-version and documented capability consistency."""

import re
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_dated_release_notes_match():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    version = re.escape(metadata["project"]["version"])
    entries = re.findall(
        rf"^## {version} - (\d{{4}}-\d{{2}}-\d{{2}})\s*\n"
        r"(.*?)(?=^## |\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    assert len(entries) == 1, "Expected one changelog entry for the package version"
    release_date, release_notes = entries[0]
    date.fromisoformat(release_date)
    assert "### Added" in release_notes
    assert "### Limitations" in release_notes
    release_badge = (
        "[![Release](https://img.shields.io/github/v/release/"
        "kelly-fleming/rag-reliability-lab)]"
        "(https://github.com/kelly-fleming/rag-reliability-lab/releases/latest)"
    )
    assert release_badge in readme, "README must include the dynamic release badge"
    assert "](CHANGELOG.md)" in readme


def test_current_api_and_source_versions_match_package_metadata(monkeypatch):
    monkeypatch.delenv("RAG_LAB_MODEL_DIR", raising=False)
    monkeypatch.delenv("RAG_LAB_CACHE_DIR", raising=False)
    from rag_reliability_lab import __version__
    from rag_reliability_lab.api import app, create_app

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = metadata["project"]["version"]
    application = create_app()
    assert __version__ == app.version == application.version == version
    assert application.openapi()["info"]["version"] == version


def test_current_answer_limits_and_historical_release_limits():
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    historical = re.search(
        r"^## 0\.1\.0 - \d{4}-\d{2}-\d{2}\s*\n(.*?)(?=^## |\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    assert historical, "Preserve the historical v0.1.0 release entry"
    historical_notes = " ".join(historical.group(1).split())
    assert "retrieval-only" in readme
    assert "does not generate answers or measure answer grounding" in readme
    assert (
        "no LLM answer generation, embeddings, live cloud integrations"
        in historical_notes
    )
    assert "No quality claims or benchmark metric values" in historical_notes


def test_current_release_describes_optional_semantics_and_substantive_limits():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = re.escape(metadata["project"]["version"])
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    current = re.search(
        rf"^## {version} - \d{{4}}-\d{{2}}-\d{{2}}\s*\n(.*?)(?=^## |\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    assert current
    notes = " ".join(current.group(1).split())
    assert "optional local semantic retrieval" in notes
    assert "Hybrid retrieval" in notes and "Reciprocal Rank Fusion" in notes
    assert "schema 3" in notes
    assert "Default BM25 and schema-1 reporting remain available" in notes
    assert "no answer generation or answer-grounding evaluation" in notes
    assert "not calibrated confidence" in notes
    assert (
        "Synthetic fixtures and authored labels do not establish real-world quality"
        in notes
    )
    assert "production readiness" in notes
