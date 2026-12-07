"""Hand-computed batch metrics using explicit lookup-vector test fixtures."""

import json
from pathlib import Path

import pytest

from rag_reliability_lab import evaluation
from rag_reliability_lab.embeddings import (
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
)
from rag_reliability_lab.evaluation import EvaluationError, evaluate
from rag_reliability_lab.model_preparation import prepare_model
from rag_reliability_lab.models import Document, EvaluationQuery
from rag_reliability_lab.reporting import serialize_report
from rag_reliability_lab.retrieval import BM25Retriever
from rag_reliability_lab.runtime import RetrievalConfiguration
from rag_reliability_lab.semantic import SemanticRetriever


class BatchFixtureProvider:
    """Deterministic test-only vectors; provenance identifies their origin."""

    provenance = EmbeddingProvenance(
        EmbeddingSettings(), "test-fixture", "batch-fixture-v1", (("fixture", "1"),)
    )

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        table = {
            "One\n\nbody": [1, 0],
            "Two\n\nbody": [1, 0],
            "Three\n\nbody": [0, 1],
            "multi": [1, 0],
            "none": [-1, -1],
            "third": [0, 1],
        }
        return [table[text] + [0] * 382 for text in texts]


@pytest.fixture
def corpus():
    return (
        Document("b", "Two", "body", ()),
        Document("a", "One", "body", ()),
        Document("c", "Three", "body", ()),
    )


def queries():
    return [
        EvaluationQuery("q-003", "multi", ("a", "c")),
        EvaluationQuery("q-001", "none", ("b",)),
        EvaluationQuery("q-002", "third", ("c",)),
    ]


def test_hand_computed_semantic_batch_reuses_index_and_owns_metadata(corpus):
    provider = BatchFixtureProvider()
    index = SemanticRetriever(corpus, provider=provider)
    records = queries()
    report = evaluate(corpus, records, 2, prepared_retriever=index)
    assert provider.calls == [
        ("Two\n\nbody", "One\n\nbody", "Three\n\nbody"),
        ("multi",),
        ("none",),
        ("third",),
    ]
    assert [row["query_id"] for row in report["per_query"]] == [
        "q-003",
        "q-001",
        "q-002",
    ]
    assert [
        [hit["document_id"] for hit in row["results"]] for row in report["per_query"]
    ] == [["a", "b"], [], ["c"]]
    assert [row["metrics"] for row in report["per_query"]] == [
        {"precision_at_k": 0.5, "recall_at_k": 0.5, "reciprocal_rank_at_k": 1.0},
        {"precision_at_k": 0.0, "recall_at_k": 0.0, "reciprocal_rank_at_k": 0.0},
        {"precision_at_k": 0.5, "recall_at_k": 1.0, "reciprocal_rank_at_k": 1.0},
    ]
    assert report["aggregate"] == {
        "precision_at_k": 1 / 3,
        "recall_at_k": 0.5,
        "mrr_at_k": 2 / 3,
    }
    metadata = report["retrieval_metadata"]
    assert metadata["algorithm"] == "semantic"
    assert metadata["provenance"] == provider.provenance
    assert metadata["provenance"].provider_kind == "test-fixture"
    assert len(metadata["corpus_fingerprint"]) == 64
    metadata["algorithm_parameters"]["similarity"] = "changed"
    assert index.evaluation_metadata["algorithm_parameters"]["similarity"] == "cosine"
    report["per_query"][0]["relevant_document_ids"].clear()
    assert records[0].relevant_document_ids == ("a", "c")


def test_default_bm25_constructs_one_index_for_the_batch(corpus, monkeypatch):
    from rag_reliability_lab import retrieval

    original = retrieval.BM25Index
    constructions = []

    def build(documents):
        constructions.append(documents)
        return original(documents)

    monkeypatch.setattr(retrieval, "BM25Index", build)
    records = [
        EvaluationQuery("q-001", "body", ("a",)),
        EvaluationQuery("q-002", "One", ("a",)),
    ]
    report = evaluate(corpus, records)
    assert constructions == [corpus]
    assert report["retrieval_metadata"] == BM25Retriever(corpus).evaluation_metadata


@pytest.mark.parametrize(
    "invalid",
    [
        EvaluationQuery("q-002", " ", ("a",)),
        EvaluationQuery("q-002", "x" * 501, ("a",)),
        EvaluationQuery("q-002", "third", ()),
        EvaluationQuery("q-002", "third", ("absent",)),
        EvaluationQuery("q-002", "third", ("a", "a")),
        EvaluationQuery("q-002", "third", (True,)),
    ],
)
def test_later_invalid_query_or_gold_rejected_before_any_resource_work(
    corpus, monkeypatch, invalid
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid batch reached resource construction")

    monkeypatch.setattr(evaluation, "prepare_retriever", forbidden)
    with pytest.raises(EvaluationError):
        evaluate(corpus, [queries()[0], invalid], provider_factory=forbidden)


def test_failure_mid_batch_returns_no_partial_report(corpus):
    class FailedBatchFixtureProvider(BatchFixtureProvider):
        def encode(self, texts):
            if texts == ("none",):
                raise EmbeddingProviderError("Embedding inference failed.")
            return super().encode(texts)

    provider = FailedBatchFixtureProvider()
    index = SemanticRetriever(corpus, provider=provider)
    with pytest.raises(EvaluationError, match="^Embedding inference failed.$"):
        evaluate(corpus, queries(), prepared_retriever=index)
    assert provider.calls[-1] == ("multi",)


def test_injected_corpus_mismatch_is_rejected(corpus):
    index = SemanticRetriever(reversed(corpus), provider=BatchFixtureProvider())
    with pytest.raises(EvaluationError, match="corpus does not match"):
        evaluate(corpus, queries(), prepared_retriever=index)


def test_injected_index_rejects_conflicting_runtime_selection(corpus):
    index = SemanticRetriever(corpus, provider=BatchFixtureProvider())
    with pytest.raises(EvaluationError, match="cannot be combined"):
        evaluate(corpus, queries(), prepared_retriever=index, algorithm="semantic")


def test_serializer_identifies_semantic_evaluation(corpus):
    report = evaluate(
        corpus,
        queries(),
        prepared_retriever=SemanticRetriever(corpus, provider=BatchFixtureProvider()),
    )
    serialized = json.loads(serialize_report(report))
    assert serialized["schema_version"] == "2"
    assert serialized["algorithm"] == "semantic"
    assert serialized["embedding_provenance"]["provider_kind"] == "test-fixture"


def test_runtime_configuration_builds_one_provider_for_full_batch(tmp_path, corpus):
    def download(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
        return str(path)

    directory = tmp_path / "model"
    prepare_model(directory, downloader=download)
    providers = []

    def factory(path):
        assert path == directory
        provider = BatchFixtureProvider()
        providers.append(provider)
        return provider

    report = evaluate(
        corpus,
        queries(),
        2,
        configuration=RetrievalConfiguration("semantic", directory),
        provider_factory=factory,
    )
    assert len(providers) == 1
    assert len(providers[0].calls) == 4
    assert report["aggregate"]["mrr_at_k"] == 2 / 3
