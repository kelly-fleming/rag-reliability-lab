"""Temporary-directory cache cases with explicitly fake embedding fixtures."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingSettings
from rag_reliability_lab.models import Document
from rag_reliability_lab.semantic import SemanticRetriever
from rag_reliability_lab.vector_cache import (
    DocumentVectorCache,
    VectorCacheError,
    document_cache_identity,
)


class CacheFixtureProvider:
    """Test-only vectors with counted calls, never a real model adapter."""

    def __init__(self, version="1", runtime="1"):
        self.provenance = EmbeddingProvenance(
            EmbeddingSettings(), "test-fixture", version, (("fixture", runtime),)
        )
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [[1.0] + [0.0] * 383 for text in texts]


@pytest.fixture
def docs():
    return [
        Document("a", "Title", "Body", ("tag",)),
        Document("b", "Other", "Text", ()),
    ]


def test_hit_skips_documents_but_each_query_is_encoded_and_never_persisted(
    tmp_path, docs
):
    cache = DocumentVectorCache(tmp_path)
    first = CacheFixtureProvider()
    cold = SemanticRetriever(docs, provider=first, cache=cache)
    expected = cold.retrieve("private query")
    path = next(tmp_path.glob("*.json"))
    before = path.read_bytes()
    second = CacheFixtureProvider()
    warm = SemanticRetriever(docs, provider=second, cache=cache)
    assert second.calls == []
    assert warm.retrieve("private query") == expected
    warm.retrieve("another private query")
    assert second.calls == [("private query",), ("another private query",)]
    assert first.calls == [("Title\n\nBody", "Other\n\nText"), ("private query",)]
    assert path.read_bytes() == before
    assert b"private query" not in before
    assert b"Title" not in before
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize(
    "change", ["title", "body", "id", "order", "adapter", "runtime"]
)
def test_changed_identity_reencodes(tmp_path, docs, change):
    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    changed = list(docs)
    provider = CacheFixtureProvider()
    if change in ("title", "body", "id"):
        changed[0] = replace(docs[0], **{change: "different"})
    elif change == "order":
        changed.reverse()
    elif change == "adapter":
        provider = CacheFixtureProvider(version="2")
    else:
        provider = CacheFixtureProvider(runtime="2")
    SemanticRetriever(changed, provider=provider, cache=cache)
    assert len(provider.calls) == 1
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_tags_do_not_invalidate_and_runtime_order_is_canonical(tmp_path, docs):
    cache = DocumentVectorCache(tmp_path)
    first = CacheFixtureProvider()
    first.provenance = replace(
        first.provenance, runtime_versions=(("z", "1"), ("a", "2"))
    )
    SemanticRetriever(docs, provider=first, cache=cache)
    second = CacheFixtureProvider()
    second.provenance = replace(
        first.provenance, runtime_versions=(("a", "2"), ("z", "1"))
    )
    changed = [replace(doc, tags=("new",)) for doc in docs]
    SemanticRetriever(changed, provider=second, cache=cache)
    assert second.calls == []
    assert document_cache_identity(docs, first.provenance) == document_cache_identity(
        changed, second.provenance
    )


@pytest.mark.parametrize(
    "damage",
    [
        "truncated",
        "malformed",
        "nonobject",
        "duplicate-key",
        "schema",
        "fingerprint",
        "missing-id",
        "duplicate-id",
        "count",
        "dimension",
        "nonfinite",
        "zero",
        "boolean",
        "missing-vectors",
    ],
)
def test_invalid_entries_reencode_and_replace_then_reuse(tmp_path, docs, damage):
    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    path = next(tmp_path.glob("*.json"))
    entry = json.loads(path.read_text(encoding="utf-8"))
    if damage == "truncated":
        raw = '{"identity":'
    elif damage == "malformed":
        raw = "not JSON"
    elif damage == "nonobject":
        raw = "[]"
    elif damage == "duplicate-key":
        raw = '{"identity":{},"identity":{}}'
    else:
        if damage == "schema":
            entry["identity"]["schema"] = 999
        elif damage == "fingerprint":
            entry["fingerprint"] = "wrong"
        elif damage == "missing-id":
            entry["identity"]["document_ids"].pop()
        elif damage == "duplicate-id":
            entry["identity"]["document_ids"] = ["a", "a"]
        elif damage == "count":
            entry["vectors"].pop()
        elif damage == "dimension":
            entry["vectors"][0].pop()
        elif damage == "nonfinite":
            entry["vectors"][0][0] = float("inf")
        elif damage == "zero":
            entry["vectors"][0] = [0] * 384
        elif damage == "boolean":
            entry["vectors"][0][0] = True
        elif damage == "missing-vectors":
            del entry["vectors"]
        raw = json.dumps(entry)
    path.write_text(raw, encoding="utf-8")
    rebuilding = CacheFixtureProvider()
    SemanticRetriever(docs, provider=rebuilding, cache=cache)
    assert len(rebuilding.calls) == 1
    warm = CacheFixtureProvider()
    SemanticRetriever(docs, provider=warm, cache=cache)
    assert warm.calls == []


@pytest.mark.parametrize(
    "field",
    [
        "model_id",
        "revision",
        "dimensions",
        "max_sequence_length",
        "normalize",
        "dtype",
        "backend",
        "batch_size",
        "prompt",
        "trust_remote_code",
        "text_recipe_version",
    ],
)
def test_incompatible_cached_model_or_settings_never_reused(tmp_path, docs, field):
    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    path = next(tmp_path.glob("*.json"))
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["identity"]["provenance"]["settings"][field] = "incompatible"
    path.write_text(json.dumps(entry), encoding="utf-8")
    provider = CacheFixtureProvider()
    SemanticRetriever(docs, provider=provider, cache=cache)
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "bad_docs",
    [
        [],
        [Document("", "x", "y", ())],
        [False],
        [Document("a", "x", "y", ()), Document("a", "z", "w", ())],
    ],
)
def test_cache_boundary_rejects_invalid_identity_before_encoding(tmp_path, bad_docs):
    def unexpected():
        raise AssertionError("Invalid identity reached encoding")

    with pytest.raises(VectorCacheError):
        DocumentVectorCache(tmp_path).load_or_encode(
            bad_docs, CacheFixtureProvider().provenance, unexpected
        )
    assert list(tmp_path.iterdir()) == []


def test_no_cache_is_default_and_construction_does_no_io(tmp_path, docs):
    directory = tmp_path / "unused"
    DocumentVectorCache(directory)
    provider = CacheFixtureProvider()
    SemanticRetriever(docs, provider=provider).retrieve("q")
    assert len(provider.calls) == 2
    assert not directory.exists()


def test_invalid_utf8_rebuilds(tmp_path, docs):
    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    path = next(tmp_path.glob("*.json"))
    path.write_bytes(b"\xff\xfe")
    provider = CacheFixtureProvider()
    SemanticRetriever(docs, provider=provider, cache=cache)
    assert len(provider.calls) == 1


def test_atomic_replacement_exposes_only_complete_entries(tmp_path, docs, monkeypatch):
    from rag_reliability_lab import vector_cache

    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    destination = next(tmp_path.glob("*.json"))
    destination.write_text("broken", encoding="utf-8")
    original_replace = vector_cache.os.replace
    observed = []

    def inspect_replace(source, target):
        source = Path(source)
        assert source.parent == destination.parent
        assert source != destination
        assert destination.read_text(encoding="utf-8") == "broken"
        entry = json.loads(source.read_text(encoding="utf-8"))
        assert len(entry["vectors"]) == len(docs)
        observed.append(entry)
        original_replace(source, target)

    monkeypatch.setattr(vector_cache.os, "replace", inspect_replace)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    assert json.loads(destination.read_text(encoding="utf-8")) == observed[0]
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("stage", ["create", "flush", "replace"])
def test_write_failures_preserve_previous_entry_and_clean_temps(
    tmp_path, docs, monkeypatch, stage
):
    from rag_reliability_lab import vector_cache

    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    destination = next(tmp_path.glob("*.json"))
    destination.write_text("invalid old entry", encoding="utf-8")

    def fail(*args, **kwargs):
        raise PermissionError("private filesystem details")

    if stage == "create":
        monkeypatch.setattr(vector_cache.tempfile, "NamedTemporaryFile", fail)
    elif stage == "flush":
        monkeypatch.setattr(vector_cache.os, "fsync", fail)
    else:
        monkeypatch.setattr(vector_cache.os, "replace", fail)
    with pytest.raises(
        VectorCacheError, match="^Unable to write document vector cache.$"
    ):
        SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    assert destination.read_text(encoding="utf-8") == "invalid old entry"
    assert list(tmp_path.glob("*.tmp")) == []


def test_interruption_cleans_temporary_and_preserves_destination(
    tmp_path, docs, monkeypatch
):
    from rag_reliability_lab import vector_cache

    cache = DocumentVectorCache(tmp_path)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    destination = next(tmp_path.glob("*.json"))
    destination.write_text("old", encoding="utf-8")

    def interrupt(*args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(vector_cache.os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt):
        SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    assert destination.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob("*.tmp")) == []


def test_competing_writers_use_distinct_complete_temporary_files(
    tmp_path, docs, monkeypatch
):
    from rag_reliability_lab import vector_cache

    outer = DocumentVectorCache(tmp_path)
    inner = DocumentVectorCache(tmp_path)
    original_replace = vector_cache.os.replace
    pending = []
    entries = []

    def interleave(source, destination):
        pending.append(Path(source))
        entries.append(json.loads(Path(source).read_text(encoding="utf-8")))
        if len(pending) == 1:
            SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=inner)
            assert Path(source).exists()
        original_replace(source, destination)

    monkeypatch.setattr(vector_cache.os, "replace", interleave)
    SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=outer)
    assert len(pending) == 2 and pending[0] != pending[1]
    assert entries[0] == entries[1]
    assert list(tmp_path.glob("*.tmp")) == []
    assert (
        json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
        == entries[0]
    )


@pytest.mark.parametrize("location", ["equal", "child", "parent"])
@pytest.mark.parametrize("kind", ["fixture", "model"])
def test_protected_directory_overlap_refused_before_encoding(
    tmp_path, docs, location, kind
):
    protected = tmp_path / "protected"
    directory = {"equal": protected, "child": protected / "cache", "parent": tmp_path}[
        location
    ]
    options = (
        {"fixture_dirs": (protected,)}
        if kind == "fixture"
        else {"model_dir": protected}
    )
    cache = DocumentVectorCache(directory, **options)
    provider = CacheFixtureProvider()
    with pytest.raises(VectorCacheError, match="overlaps a protected"):
        SemanticRetriever(docs, provider=provider, cache=cache)
    assert provider.calls == []
    assert not protected.exists()


def test_source_fixtures_are_always_protected(docs):
    source_data = Path(__file__).resolve().parents[1] / "data"
    provider = CacheFixtureProvider()
    with pytest.raises(VectorCacheError, match="overlaps a protected"):
        SemanticRetriever(
            docs, provider=provider, cache=DocumentVectorCache(source_data)
        )
    assert provider.calls == []


@pytest.mark.parametrize("linked", ["entry", "directory", "ancestor"])
def test_linked_destinations_rejected_before_encoding(
    tmp_path, docs, monkeypatch, linked
):
    directory = tmp_path / "cache"
    original = Path.is_symlink

    def is_link(path):
        if linked == "entry" and path.suffix == ".json":
            return True
        if linked == "directory" and path == directory:
            return True
        if linked == "ancestor" and path == tmp_path:
            return True
        return original(path)

    monkeypatch.setattr(Path, "is_symlink", is_link)
    provider = CacheFixtureProvider()
    with pytest.raises(VectorCacheError, match="must not use symbolic links"):
        SemanticRetriever(docs, provider=provider, cache=DocumentVectorCache(directory))
    assert provider.calls == []
    assert not directory.exists()


def test_destination_link_rechecked_before_replacement(tmp_path, docs, monkeypatch):
    from rag_reliability_lab import vector_cache

    directory = tmp_path / "cache"
    cache = DocumentVectorCache(directory)
    original_is_link = Path.is_symlink
    ready = False

    def is_link(path):
        return (ready and path.suffix == ".json") or original_is_link(path)

    def mark_link(fd):
        nonlocal ready
        ready = True

    monkeypatch.setattr(Path, "is_symlink", is_link)
    monkeypatch.setattr(vector_cache.os, "fsync", mark_link)
    with pytest.raises(VectorCacheError, match="must not use symbolic links"):
        SemanticRetriever(docs, provider=CacheFixtureProvider(), cache=cache)
    assert list(directory.iterdir()) == []
