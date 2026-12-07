"""Runtime construction uses prepared tiny files and explicit fake providers."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rag_reliability_lab.embeddings import (
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
)
from rag_reliability_lab.model_preparation import ModelPreparationError, prepare_model
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import (
    BM25Retriever,
    RetrievalError,
    prepare_retriever,
    retrieve,
)
from rag_reliability_lab.runtime import (
    RetrievalConfiguration,
    RuntimeConfigurationError,
    build_retriever,
)
from rag_reliability_lab.semantic import SemanticError, SemanticRetriever
from rag_reliability_lab.vector_cache import DocumentVectorCache, VectorCacheError


class RuntimeFixtureProvider:
    """Test-only lookup vectors, with encoding calls observable by the caller."""

    provenance = EmbeddingProvenance(
        EmbeddingSettings(), "test-fixture", "runtime-fixture-v1", (("fixture", "1"),)
    )

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [
            ([0.0, 1.0] if text == "Network\n\nroute" else [1.0, 0.0]) + [0.0] * 382
            for text in texts
        ]


@pytest.fixture
def prepared_dir(tmp_path):
    def download(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture only")
        return str(path)

    directory = tmp_path / "model"
    prepare_model(directory, downloader=download)
    return directory


@pytest.fixture
def docs():
    return [
        Document("a", "Automobile", "repair", ()),
        Document("b", "Network", "route", ()),
    ]


def test_default_and_explicit_bm25_preserved(docs, monkeypatch):
    from rag_reliability_lab import model_preparation

    def forbidden(*args, **kwargs):
        raise AssertionError("BM25 accessed model resources")

    monkeypatch.setattr(model_preparation, "validate_prepared_model", forbidden)
    index = build_retriever(docs)
    assert isinstance(index, BM25Retriever)
    assert retrieve(docs, "repair") == index.retrieve("repair")
    assert retrieve(
        docs, "repair", configuration=RetrievalConfiguration()
    ) == index.retrieve("repair")


@pytest.mark.parametrize(
    "options",
    [
        {"algorithm": "unknown"},
        {"algorithm": None},
        {"algorithm": "semantic"},
        {"model_dir": "model"},
        {"cache_dir": "cache"},
        {"algorithm": "semantic", "model_dir": ""},
        {"algorithm": "semantic", "model_dir": False},
    ],
)
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(RuntimeConfigurationError):
        RetrievalConfiguration(**options)


def test_configuration_is_immutable_and_owns_paths():
    configuration = RetrievalConfiguration("semantic", "model", "cache")
    assert configuration.model_dir == Path("model")
    assert configuration.cache_dir == Path("cache")
    assert "model_dir" not in repr(configuration)
    with pytest.raises(FrozenInstanceError):
        configuration.algorithm = "bm25"


def test_semantic_service_and_prepared_batch_reuse(prepared_dir, docs):
    providers = []

    def factory(directory):
        assert directory == prepared_dir
        provider = RuntimeFixtureProvider()
        providers.append(provider)
        return provider

    configuration = RetrievalConfiguration("semantic", prepared_dir)
    index = prepare_retriever(
        docs, configuration=configuration, provider_factory=factory
    )
    assert isinstance(index, SemanticRetriever)
    assert index.retrieve("vehicle")[0]["document_id"] == "a"
    index.retrieve("second query")
    assert len(providers) == 1
    assert providers[0].calls == [
        ("Automobile\n\nrepair", "Network\n\nroute"),
        ("vehicle",),
        ("second query",),
    ]
    assert retrieve(docs, "vehicle") == []
    assert (
        retrieve(
            docs, "vehicle", configuration=configuration, provider_factory=factory
        )[0]["document_id"]
        == "a"
    )
    assert len(providers) == 2


def test_cache_cold_warm_and_unchanged_inputs(prepared_dir, tmp_path, docs):
    directory = tmp_path / "cache"
    configuration = RetrievalConfiguration("semantic", prepared_dir, directory)
    before_docs = tuple(docs)
    before_model = {
        path.relative_to(prepared_dir): path.read_bytes()
        for path in prepared_dir.rglob("*")
        if path.is_file()
    }
    cold = RuntimeFixtureProvider()
    first = retrieve(
        docs, "vehicle", configuration=configuration, provider_factory=lambda path: cold
    )
    warm = RuntimeFixtureProvider()
    second = retrieve(
        docs, "vehicle", configuration=configuration, provider_factory=lambda path: warm
    )
    assert first == second
    assert cold.calls == [("Automobile\n\nrepair", "Network\n\nroute"), ("vehicle",)]
    assert warm.calls == [("vehicle",)]
    assert tuple(docs) == before_docs
    assert {
        path.relative_to(prepared_dir): path.read_bytes()
        for path in prepared_dir.rglob("*")
        if path.is_file()
    } == before_model
    assert len(list(directory.glob("*.json"))) == 1


def test_disabled_cache_never_constructs_or_writes_cache(
    prepared_dir, docs, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled cache was constructed")

    monkeypatch.setattr(DocumentVectorCache, "__init__", forbidden)
    retrieve(
        docs,
        "vehicle",
        configuration=RetrievalConfiguration("semantic", prepared_dir),
        provider_factory=lambda path: RuntimeFixtureProvider(),
    )


def test_cache_model_overlap_fails_before_provider_work(prepared_dir, docs):
    def forbidden(path):
        raise AssertionError("Invalid cache reached provider")

    with pytest.raises(VectorCacheError, match="overlaps a protected"):
        build_retriever(
            docs,
            configuration=RetrievalConfiguration(
                "semantic", prepared_dir, prepared_dir
            ),
            provider_factory=forbidden,
        )


def test_custom_fixture_directory_is_forwarded_to_cache(prepared_dir, tmp_path, docs):
    fixture_dir = tmp_path / "fixtures"
    with pytest.raises(VectorCacheError, match="overlaps a protected"):
        build_retriever(
            docs,
            configuration=RetrievalConfiguration("semantic", prepared_dir, fixture_dir),
            fixture_dirs=(fixture_dir,),
            provider_factory=lambda path: RuntimeFixtureProvider(),
        )


def test_invalid_manifest_fails_before_factory_and_never_prepares(
    tmp_path, docs, monkeypatch
):
    from rag_reliability_lab import model_preparation

    def forbidden(*args, **kwargs):
        raise AssertionError("Inference attempted preparation or provider construction")

    monkeypatch.setattr(model_preparation, "prepare_model", forbidden)
    monkeypatch.setattr(model_preparation, "_download_file", forbidden)
    with pytest.raises(ModelPreparationError):
        build_retriever(
            docs,
            configuration=RetrievalConfiguration("semantic", tmp_path / "absent"),
            provider_factory=forbidden,
        )


def test_default_semantic_provider_selection_is_real_adapter(
    prepared_dir, docs, monkeypatch
):
    from rag_reliability_lab import sentence_transformer_adapter

    calls = []

    def adapter(directory):
        calls.append(directory)
        raise EmbeddingProviderError("Semantic dependencies are unavailable.")

    monkeypatch.setattr(
        sentence_transformer_adapter, "SentenceTransformerProvider", adapter
    )
    with pytest.raises(EmbeddingProviderError, match="dependencies are unavailable"):
        build_retriever(
            docs, configuration=RetrievalConfiguration("semantic", prepared_dir)
        )
    assert calls == [prepared_dir]


@pytest.mark.parametrize("phase", ["provenance", "encode"])
def test_typed_provider_failure_survives_runtime_path(prepared_dir, docs, phase):
    failure = EmbeddingProviderError("Embedding resources are unavailable.")

    class FailedFixtureProvider(RuntimeFixtureProvider):
        @property
        def provenance(self):
            if phase == "provenance":
                raise failure
            return RuntimeFixtureProvider.provenance

        def encode(self, texts):
            raise failure

    with pytest.raises(EmbeddingProviderError) as caught:
        build_retriever(
            docs,
            configuration=RetrievalConfiguration("semantic", prepared_dir),
            provider_factory=lambda path: FailedFixtureProvider(),
        )
    assert caught.value is failure


def test_cache_write_failure_propagates(prepared_dir, tmp_path, docs, monkeypatch):
    def fail(*args, **kwargs):
        raise VectorCacheError("Unable to write document vector cache.")

    monkeypatch.setattr(DocumentVectorCache, "_write", fail)
    with pytest.raises(VectorCacheError, match="Unable to write"):
        retrieve(
            docs,
            "q",
            configuration=RetrievalConfiguration(
                "semantic", prepared_dir, tmp_path / "cache"
            ),
            provider_factory=lambda path: RuntimeFixtureProvider(),
        )


def test_unexpected_factory_error_is_generic(prepared_dir, docs):
    def fail(path):
        raise RuntimeError("private path and token")

    with pytest.raises(
        SemanticError, match="^Embedding provider construction failed.$"
    ):
        build_retriever(
            docs,
            configuration=RetrievalConfiguration("semantic", prepared_dir),
            provider_factory=fail,
        )


def test_semantic_selection_cannot_be_overridden_by_full_retriever_factory(
    prepared_dir, docs
):
    with pytest.raises(RuntimeConfigurationError, match="requires a prepared model"):
        retrieve(docs, "q", algorithm="semantic")
    with pytest.raises(RetrievalError, match="cannot override semantic selection"):
        prepare_retriever(
            docs,
            configuration=RetrievalConfiguration("semantic", prepared_dir),
            retriever_factory=lambda corpus: BM25Retriever(corpus),
        )


def test_conflicting_or_meaningless_hooks_are_rejected(prepared_dir, docs):
    with pytest.raises(RuntimeConfigurationError, match="not both"):
        retrieve(
            docs, "q", algorithm="semantic", configuration=RetrievalConfiguration()
        )
    with pytest.raises(
        RuntimeConfigurationError, match="Embedding providers require semantic"
    ):
        retrieve(docs, "q", provider_factory=lambda path: RuntimeFixtureProvider())


def test_invalid_query_rejected_before_semantic_resources(tmp_path, docs, monkeypatch):
    from rag_reliability_lab import model_preparation

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid query reached resource work")

    monkeypatch.setattr(model_preparation, "validate_prepared_model", forbidden)
    with pytest.raises(RetrievalError, match="Query must not be empty"):
        retrieve(
            docs,
            " ",
            configuration=RetrievalConfiguration("semantic", tmp_path / "absent"),
            provider_factory=forbidden,
        )
