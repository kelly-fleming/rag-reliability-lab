"""Static local documentation references; no CLI commands are executed."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_required_references_and_local_documentation_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in (
        "docs/DATASET.md",
        "docs/METRICS.md",
        "docs/ARCHITECTURE.md",
    ):
        assert f"]({target})" in readme
    documents = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        ROOT / "CHANGELOG.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            if "://" in target or target.startswith("#"):
                continue
            path = target.split("#", 1)[0]
            assert (document.parent / path).is_file(), (
                f"Missing link in {document.name}: {target}"
            )


def test_readme_documents_current_commands_and_verification_scope():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for command in (
        "uv sync --locked",
        "uv run --locked rag-lab retrieve",
        "uv run --locked rag-lab evaluate",
        "--host 127.0.0.1 --port 8000",
        "uv run --locked ruff check .",
        "uv run --locked ruff format --check .",
        "uv run --locked pytest -q",
    ):
        assert command in readme
    assert "retrieval-only" in readme
    assert "does not generate" in readme
    assert "Gold judgments require operator review before publishing scores" in readme
    assert "not probabilities or confidence estimates" in readme


def test_semantic_usage_documents_explicit_offline_resources_and_comparisons():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for text in (
        "uv sync --locked --extra semantic",
        "rag-lab prepare-model --model-dir .rag-models/minilm",
        "--algorithm semantic --model-dir .rag-models/minilm",
        "--algorithm bm25 --data-dir data --k 5",
        "--model-dir .rag-models/minilm --data-dir data --k 5",
        "--cache-dir .rag-cache",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "RAG_LAB_MODEL_DIR",
        "RAG_LAB_CACHE_DIR",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
        "https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html",
    ):
        assert text in readme
    prose = " ".join(readme.split())
    for limit in (
        "Query/evaluation never prepare or download weights",
        "Query vectors are never cached",
        "256-wordpiece sequence limit is truncated",
        "no cross-machine byte identity",
        "no production-readiness assurance",
    ):
        assert limit in prose


def test_validation_separates_installation_fixtures_and_real_model_procedures():
    text = (ROOT / "docs/VALIDATION.md").read_text(encoding="utf-8")
    for command in (
        "uv lock",
        "git diff -- pyproject.toml uv.lock",
        "uv venv --clear --python 3.12 .venv",
        "uv sync --locked",
        "uv sync --locked --extra semantic",
        "uv build",
        "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        "docker compose restart api",
        "docker compose up -d --wait",
        "python tests/docker_smoke.py",
        "rag-lab prepare-model --model-dir .rag-models/minilm",
        "--cache-dir .rag-cache --output reports/semantic-warm.json",
    ):
        assert command in text
    prose = " ".join(text.split())
    assert "No real weights or semantic extra are required" in prose
    assert "That evidence describes v0.1.0" in prose
    assert "Dependency and tool installation can access package servers" in prose


def test_hybrid_quickstart_and_comparison_reference_current_contract():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    api = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    metrics = (ROOT / "docs/METRICS.md").read_text(encoding="utf-8")
    validation = (ROOT / "docs/VALIDATION.md").read_text(encoding="utf-8")
    assert "--algorithm hybrid --model-dir .rag-models/minilm" in readme
    assert "## Compare BM25, semantic, and hybrid" in validation
    assert "VALIDATION.md#compare-bm25-semantic-and-hybrid" in readme
    assert '"algorithm":"hybrid"' in api and "schema 3" in api
    assert "1 / (60 + rank)" in metrics and "`component_parameters`" in metrics


def test_semantic_security_and_api_boundaries_remain_substantive():
    security = " ".join((ROOT / "SECURITY.md").read_text(encoding="utf-8").split())
    api = " ".join((ROOT / "docs/API.md").read_text(encoding="utf-8").split())
    metrics = " ".join((ROOT / "docs/METRICS.md").read_text(encoding="utf-8").split())
    assert "not an independent signature" in security
    assert "Vectors can still encode information about text" in security
    assert "host-path omission does not anonymize content" in security
    assert "API requests select only enabled algorithms" in security
    assert "Payloads cannot select paths" in api
    assert "API requests never prepare or download weights" in api
    assert "No algorithm field means BM25" in api
    assert (
        "Cosine scores are ranking signals, not calibrated confidence values" in metrics
    )
    assert "do not measure answer accuracy, grounding" in metrics
