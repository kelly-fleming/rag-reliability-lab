"""Hybrid ranking arithmetic and independently judged search cases."""

import pytest

from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingSettings
from rag_reliability_lab.evaluation import evaluate
from rag_reliability_lab.hybrid import HybridRetriever
from rag_reliability_lab.models import Document, EvaluationQuery
from rag_reliability_lab.retrieval import BM25Retriever, RetrievalError
from rag_reliability_lab.semantic import SemanticRetriever


class RankedIndex:
    def __init__(self, documents, ranked_ids, *, score_scale=1.0):
        self.documents = documents
        self.ranked_ids = ranked_ids
        self.score_scale = score_scale
        self.calls = []

    def retrieve(self, query, k):
        self.calls.append((query, k))
        return [
            {
                "document_id": doc_id,
                "title": "Component title",
                "rank": rank,
                "score": self.score_scale / rank,
            }
            for rank, doc_id in enumerate(self.ranked_ids[:k], start=1)
        ]


def test_rank_fusion_uses_positions_deduplicates_and_breaks_ties_by_id():
    documents = tuple(Document(name, name, "body", ()) for name in "abcz")
    bm25 = RankedIndex(documents, ["z", "a", "b"], score_scale=100.0)
    semantic = RankedIndex(documents, ["a", "z", "c"], score_scale=0.5)
    hybrid = HybridRetriever(bm25, semantic)

    hits = hybrid.retrieve("  test  ", k=4)
    assert [hit["document_id"] for hit in hits] == ["a", "z", "b", "c"]
    assert [hit["title"] for hit in hits] == ["a", "z", "b", "c"]
    assert [hit["rank"] for hit in hits] == [1, 2, 3, 4]
    assert [hit["score"] for hit in hits] == [
        1 / 61 + 1 / 62,
        1 / 61 + 1 / 62,
        1 / 63,
        1 / 63,
    ]
    assert hybrid.retrieve("test", k=1) == hits[:1]
    assert bm25.calls == semantic.calls == [("test", 20), ("test", 20)]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ([], [], []),
        (["b", "a"], [], ["b", "a"]),
        ([], ["b", "a"], ["b", "a"]),
    ],
)
def test_empty_components_are_valid_rankings(left, right, expected):
    documents = (Document("a", "A", "body", ()), Document("b", "B", "body", ()))
    hybrid = HybridRetriever(
        RankedIndex(documents, left), RankedIndex(documents, right)
    )
    assert [hit["document_id"] for hit in hybrid.retrieve("test")] == expected


def test_candidate_depth_is_per_component_independent_of_output_limit():
    ids = [f"doc-{n:03}" for n in range(1, 42)]
    documents = tuple(Document(doc_id, doc_id, "body", ()) for doc_id in ids)
    # The shared document is 20th on both lists and wins through overlap.
    bm25 = RankedIndex(documents, [*ids[:19], ids[40], ids[19]])
    semantic = RankedIndex(documents, [*ids[20:39], ids[40], ids[19]])
    hybrid = HybridRetriever(bm25, semantic)

    assert hybrid.retrieve("test", k=1) == [
        {"document_id": ids[40], "title": ids[40], "rank": 1, "score": 2 / 80}
    ]
    assert bm25.calls == semantic.calls == [("test", 20)]
    assert ids[19] not in {hit["document_id"] for hit in hybrid.retrieve("test", k=20)}


def test_source_failures_propagate_and_mismatched_indexes_are_rejected():
    first = Document("a", "A", "body", ())
    second = Document("b", "B", "body", ())

    class UnavailableIndex(RankedIndex):
        def retrieve(self, query, k):
            raise RetrievalError("Component unavailable.")

    ready = RankedIndex((first, second), ["a"])
    unavailable = UnavailableIndex((first, second), [])
    for hybrid in (
        HybridRetriever(ready, unavailable),
        HybridRetriever(unavailable, ready),
    ):
        with pytest.raises(RetrievalError, match="Component unavailable"):
            hybrid.retrieve("test")

    with pytest.raises(RetrievalError, match="same ordered corpus"):
        HybridRetriever(ready, RankedIndex((second, first), []))


def test_exact_identifier_paraphrase_and_distractors_with_authored_labels():
    documents = (
        Document("doc-001", "Prism PX17", "Restore summary permission.", ()),
        Document("doc-002", "Archive recovery", "Retrieve deleted ledger entries.", ()),
        Document("doc-003", "Prism PX18", "Restore the dashboard warning icon.", ()),
        Document("doc-004", "Invoice cleanup", "Archive paid invoices.", ()),
    )
    queries = (
        EvaluationQuery("q-001", "PX17", ("doc-001",)),
        EvaluationQuery("q-002", "Bring back erased accounting records", ("doc-002",)),
        EvaluationQuery("q-003", "archive recovery", ("doc-002",)),
    )

    class FixtureProvider:
        provenance = EmbeddingProvenance(
            EmbeddingSettings(), "test-fixture", "hybrid-case-v1", (("fixture", "1"),)
        )

        def encode(self, texts):
            vectors = {
                "Prism PX17\n\nRestore summary permission.": (0.5, -1.0),
                "Archive recovery\n\nRetrieve deleted ledger entries.": (-1.0, 1.0),
                "Prism PX18\n\nRestore the dashboard warning icon.": (1.0, -1.0),
                "Invoice cleanup\n\nArchive paid invoices.": (-1.0, -1.0),
                "PX17": (1.0, 0.0),
                "Bring back erased accounting records": (0.0, 1.0),
                "archive recovery": (0.0, 1.0),
            }
            return [(*vectors[text], *([0.0] * 382)) for text in texts]

    bm25 = BM25Retriever(documents)
    semantic = SemanticRetriever(documents, provider=FixtureProvider())
    assert semantic.retrieve("PX17", k=1)[0]["document_id"] == "doc-003"
    assert bm25.retrieve(queries[1].question) == []
    evaluation = evaluate(
        documents, queries, k=1, prepared_retriever=HybridRetriever(bm25, semantic)
    )
    assert [row["results"][0]["document_id"] for row in evaluation["per_query"]] == [
        "doc-001",
        "doc-002",
        "doc-002",
    ]
    assert evaluation["aggregate"] == {
        "precision_at_k": 1.0,
        "recall_at_k": 1.0,
        "mrr_at_k": 1.0,
    }
