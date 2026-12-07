"""Public retrieval input and JSON-result contracts."""

import json
import math

import pytest

from rag_reliability_lab.bm25 import BM25Error, BM25Index
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import (
    BM25Retriever,
    RetrievalError,
    prepare_retriever,
    retrieve,
)


@pytest.fixture
def corpus():
    return (
        Document("doc-002", "Backup", "retention policy", ()),
        Document("doc-001", "Backup", "retention policy", ()),
        Document("doc-003", "Network", "route timeout", ()),
    )


def test_matched_results_are_ranked_serializable_and_body_free(corpus):
    results = retrieve(corpus, "backup")
    assert [result["document_id"] for result in results] == ["doc-001", "doc-002"]
    assert [result["rank"] for result in results] == [1, 2]
    assert results[0]["score"] == results[1]["score"]
    for result in results:
        assert set(result) == {"document_id", "title", "rank", "score"}
        assert result["title"] == "Backup"
        assert isinstance(result["score"], float)
        assert math.isfinite(result["score"]) and result["score"] > 0
    assert json.loads(json.dumps(results, allow_nan=False)) == results


def test_limits_and_short_results(corpus):
    assert [result["document_id"] for result in retrieve(corpus, "backup", k=1)] == [
        "doc-001"
    ]
    assert len(retrieve(corpus, "backup", k=20)) == 2
    assert [result["rank"] for result in retrieve(corpus, "network", k=20)] == [1]


@pytest.mark.parametrize("query", ["unmatched", "!!!", "中文"])
def test_unmatched_queries_have_no_zero_score_padding(corpus, query):
    assert retrieve(corpus, query) == []


@pytest.mark.parametrize("k", [True, False, 0, -1, 21, 1.0, "5", None])
def test_invalid_k_is_rejected(corpus, k):
    with pytest.raises(RetrievalError, match="k must be an integer between 1 and 20"):
        retrieve(corpus, "backup", k)


@pytest.mark.parametrize("query", ["", " \n\t", None, True, 42, ["backup"]])
def test_invalid_query_is_rejected(corpus, query):
    with pytest.raises(RetrievalError):
        retrieve(corpus, query)


def test_query_length_boundary_counts_supplied_characters(corpus):
    assert len(retrieve(corpus, "backup" + " " * 494)) == 2
    with pytest.raises(RetrievalError, match="at most 500 characters"):
        retrieve(corpus, "backup" + " " * 495)
    with pytest.raises(RetrievalError, match="at most 500 characters"):
        retrieve(corpus, "x" * 501)


def test_determinism_and_corpus_immutability(corpus):
    supplied = list(corpus)
    before = tuple(supplied)
    expected = retrieve(supplied, "BACKUP backup retention")
    assert retrieve(supplied, "retention backup") == expected
    assert retrieve(supplied, "BACKUP backup retention") == expected
    assert retrieve(iter(supplied), "retention backup") == expected
    assert tuple(supplied) == before
    assert supplied[0].body == "retention policy"
    # Returned dictionaries are independent of future calls and source objects.
    expected[0]["title"] = "Changed"
    assert retrieve(supplied, "backup")[0]["title"] == "Backup"
    assert supplied[0].title == "Backup"


@pytest.mark.parametrize(
    "corpus",
    [[], None, [False], [Document("doc-001", "---", "!!!", ())]],
)
def test_corpus_errors_use_public_retrieval_error(corpus):
    with pytest.raises(RetrievalError):
        retrieve(corpus, "backup")


def test_prepared_index_is_built_once_and_owns_snapshot(corpus, monkeypatch):
    from rag_reliability_lab import retrieval

    constructions = []

    def build(documents):
        constructions.append(documents)
        return BM25Index(documents)

    monkeypatch.setattr(retrieval, "BM25Index", build)
    supplied = list(corpus)
    prepared = prepare_retriever(iter(supplied))
    supplied.clear()
    first = prepared.retrieve("backup")
    # Three length-3 documents; backup occurs once in each of two documents.
    assert first == [
        {
            "document_id": "doc-001",
            "title": "Backup",
            "rank": 1,
            "score": math.log1p(1.5 / 2.5),
        },
        {
            "document_id": "doc-002",
            "title": "Backup",
            "rank": 2,
            "score": math.log1p(1.5 / 2.5),
        },
    ]
    first[0]["title"] = "changed"
    assert prepared.retrieve("backup", k=1)[0]["title"] == "Backup"
    assert prepared.retrieve("unmatched") == []
    assert prepared.retrieve("!!!") == []
    assert prepared.retrieve("network")[0]["document_id"] == "doc-003"
    assert constructions == [corpus]
    assert corpus[0].body == "retention policy"


def test_prepared_default_limit_and_permutation_ties():
    documents = [Document(f"d-{i}", "Echo", "same", ()) for i in range(7)]
    prepared = BM25Retriever(reversed(documents))
    expected_ids = [f"d-{i}" for i in range(5)]
    assert [row["document_id"] for row in prepared.retrieve("echo")] == expected_ids
    assert prepared.retrieve("echo") == retrieve(documents, "echo")
    assert len(prepared.retrieve("echo", 20)) == 7


@pytest.mark.parametrize("query", ["", " \t", None, True, 42, "x" * 501])
def test_prepared_query_validation(corpus, query):
    with pytest.raises(RetrievalError):
        BM25Retriever(corpus).retrieve(query)


@pytest.mark.parametrize("k", [True, False, 0, -1, 21, 1.0, "5", None])
def test_prepared_limit_validation(corpus, k):
    with pytest.raises(RetrievalError, match="k must be an integer"):
        BM25Retriever(corpus).retrieve("backup", k)


def test_prepared_query_length_counts_outer_whitespace(corpus):
    prepared = BM25Retriever(corpus)
    assert len(prepared.retrieve("backup" + " " * 494)) == 2
    with pytest.raises(RetrievalError, match="at most 500 characters"):
        prepared.retrieve("backup" + " " * 495)


def test_duplicate_document_ids_rejected_in_both_paths(corpus):
    documents = [corpus[0], Document(corpus[0].id, "Other", "text", ())]
    with pytest.raises(RetrievalError, match="duplicate document IDs"):
        prepare_retriever(documents)
    with pytest.raises(RetrievalError, match="duplicate document IDs"):
        retrieve(documents, "backup")


@pytest.mark.parametrize(
    "documents",
    [[], None, [False], [Document("id", "---", "!!!", ())]],
)
def test_invalid_prepared_corpus(documents):
    with pytest.raises(RetrievalError):
        prepare_retriever(documents)


def test_explicit_selection_and_injection(corpus):
    calls = []

    def factory(documents):
        calls.append(documents)
        return BM25Retriever(documents)

    assert retrieve(
        corpus, " backup ", algorithm="bm25", retriever_factory=factory
    ) == retrieve(corpus, "backup")
    assert calls == [corpus]
    prepared = prepare_retriever(corpus, retriever_factory=factory)
    prepared.retrieve("backup")
    prepared.retrieve("network")
    assert calls == [corpus, corpus]


@pytest.mark.parametrize("algorithm", ["unknown", "BM25", "", None, True])
def test_unsupported_selection_never_calls_factory(corpus, algorithm):
    def unexpected(documents):
        raise AssertionError("Unsupported selection reached factory")

    with pytest.raises(RetrievalError, match="Unsupported retrieval algorithm"):
        retrieve(corpus, "backup", algorithm=algorithm, retriever_factory=unexpected)


def test_invalid_query_rejected_before_preparation():
    def unexpected(documents):
        raise AssertionError("Invalid query reached factory")

    with pytest.raises(RetrievalError, match="Query must not be empty"):
        retrieve(None, " ", retriever_factory=unexpected)


def test_invalid_factory_rejected(corpus):
    with pytest.raises(RetrievalError, match="factory must be callable"):
        prepare_retriever(corpus, retriever_factory=False)
    with pytest.raises(RetrievalError, match="must return a prepared retriever"):
        prepare_retriever(corpus, retriever_factory=lambda documents: None)


def test_factory_failure_propagates_without_fallback(corpus):
    def fail(documents):
        raise RetrievalError("Prepared retrieval unavailable.")

    with pytest.raises(RetrievalError, match="Prepared retrieval unavailable"):
        retrieve(corpus, "backup", retriever_factory=fail)


def test_prepared_scoring_failure_uses_public_error(corpus, monkeypatch):
    prepared = BM25Retriever(corpus)

    def fail(self, query):
        raise BM25Error("BM25 score exceeds the finite numeric range.")

    monkeypatch.setattr(BM25Index, "score", fail)
    with pytest.raises(RetrievalError, match="finite numeric range"):
        prepared.retrieve("backup")


@pytest.mark.parametrize("score", [0.0, -1.0, float("inf"), float("nan")])
def test_prepared_invalid_scores_fail_instead_of_returning_no_hits(
    corpus, monkeypatch, score
):
    prepared = BM25Retriever(corpus)
    monkeypatch.setattr(BM25Index, "score", lambda self, query: [("doc-001", score)])
    with pytest.raises(RetrievalError, match="finite positive scores"):
        prepared.retrieve("backup")
