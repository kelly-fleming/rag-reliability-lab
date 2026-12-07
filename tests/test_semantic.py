"""Hand-authored lookup vectors are test fixtures, never real model output."""

import math

import pytest

from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingSettings
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import RetrievalError, retrieve
from rag_reliability_lab.semantic import SemanticError, SemanticRetriever


def vector(x, y=0):
    return [x, y] + [0.0] * 382


class LookupFixtureProvider:
    """Deterministic test-only ordered lookup with observable encoding calls."""

    provenance = EmbeddingProvenance(
        EmbeddingSettings(), "test-fixture", "lookup-v1", (("fixture", "1"),)
    )

    def __init__(self, table):
        self.table = table
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [self.table[text] for text in texts]


def documents():
    return [
        Document("b", "Aligned", "same", ("excluded",)),
        Document("a", "Aligned", "same", ()),
        Document("c", "Diagonal", "diagonal", ()),
        Document("d", "Orthogonal", "other", ()),
        Document("e", "Opposite", "opposite", ()),
    ]


def fixture_provider():
    return LookupFixtureProvider(
        {
            "Aligned\n\nsame": vector(1),
            "Diagonal\n\ndiagonal": vector(3, 4),
            "Orthogonal\n\nother": vector(0, 1),
            "Opposite\n\nopposite": vector(-1),
            "question": vector(1),
            "reverse": vector(-1),
            "neither": [0, 0, 1] + [0] * 381,
        }
    )


def test_hand_calculated_scores_ties_shape_and_no_hits():
    provider = fixture_provider()
    index = SemanticRetriever(documents(), provider=provider)
    hits = index.retrieve(" question ")
    assert [row["document_id"] for row in hits] == ["a", "b", "c"]
    assert [row["score"] for row in hits] == pytest.approx([1, 1, 0.6])
    assert [row["rank"] for row in hits] == [1, 2, 3]
    assert all(set(row) == {"document_id", "title", "rank", "score"} for row in hits)
    assert all(math.isfinite(row["score"]) and 0 < row["score"] <= 1 for row in hits)
    assert index.retrieve("neither") == []
    assert [row["document_id"] for row in index.retrieve("reverse")] == ["e"]
    assert index.provenance.provider_kind == "test-fixture"


def test_snapshot_reuse_output_ownership_and_query_encoding_once():
    provider = fixture_provider()
    supplied = documents()
    before = tuple(supplied)
    index = SemanticRetriever(iter(supplied), provider=provider)
    assert tuple(supplied) == before
    supplied.clear()
    provider.table["Aligned\n\nsame"][0] = -1
    first = index.retrieve("question", k=1)
    first[0]["title"] = "changed"
    second = index.retrieve("question", k=20)
    assert second[0]["title"] == "Aligned"
    assert len(second) == 3
    assert provider.calls == [
        (
            "Aligned\n\nsame",
            "Aligned\n\nsame",
            "Diagonal\n\ndiagonal",
            "Orthogonal\n\nother",
            "Opposite\n\nopposite",
        ),
        ("question",),
        ("question",),
    ]


def test_input_permutation_does_not_change_ties_or_scores():
    forward = SemanticRetriever(documents(), provider=fixture_provider())
    reverse = SemanticRetriever(reversed(documents()), provider=fixture_provider())
    assert forward.retrieve("question") == reverse.retrieve("question")


def test_default_limit_and_unrounded_score_order():
    docs = [Document(str(i), "same", "text", ()) for i in range(7)]
    provider = LookupFixtureProvider({"same\n\ntext": vector(1), "q": vector(1)})
    index = SemanticRetriever(docs, provider=provider)
    assert len(index.retrieve("q")) == 5
    assert len(index.retrieve("q", 20)) == 7
    docs = [Document("a", "near", "", ()), Document("z", "exact", "", ())]
    provider = LookupFixtureProvider(
        {"near\n\n": vector(1, 0.00001), "exact\n\n": vector(1), "q": vector(1)}
    )
    hits = SemanticRetriever(docs, provider=provider).retrieve("q")
    assert [row["document_id"] for row in hits] == ["z", "a"]
    assert hits[1]["score"] < 1
    assert hits[1]["score"] > 0.999999


@pytest.mark.parametrize("scale", [1e308, 1e-320])
def test_scaled_norm_avoids_overflow_and_underflow(scale):
    provider = LookupFixtureProvider(
        {"x\n\ny": vector(scale, scale), "q": vector(1, 1)}
    )
    index = SemanticRetriever([Document("x", "x", "y", ())], provider=provider)
    assert index.retrieve("q")[0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "docs",
    [
        [],
        None,
        [False],
        [Document("", "title", "body", ())],
        [Document(1, "title", "body", ())],
        [Document("id", None, "body", ())],
        [Document("id", "title", None, ())],
        [Document("id", "x", "y", ()), Document("id", "other", "text", ())],
    ],
)
def test_invalid_corpus_fails_before_provider_work(docs):
    provider = fixture_provider()
    with pytest.raises(SemanticError):
        SemanticRetriever(docs, provider=provider)
    assert provider.calls == []


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[1]],
        [vector(0)],
        [vector(True)],
        [vector("1")],
        [vector(float("nan"))],
        [vector(float("inf"))],
        [vector(10**1000)],
        [vector(1), vector(1)],
        None,
    ],
)
@pytest.mark.parametrize("at_query", [False, True])
def test_invalid_vectors_abort_document_or_query_operation(bad, at_query):
    class InvalidFixtureProvider(LookupFixtureProvider):
        def encode(self, texts):
            if not at_query or texts == ("q",):
                return bad
            return [vector(1)]

    provider = InvalidFixtureProvider({})
    with pytest.raises(SemanticError, match="invalid vectors"):
        index = SemanticRetriever([Document("id", "x", "y", ())], provider=provider)
        index.retrieve("q")


@pytest.mark.parametrize(
    "query,k",
    [
        ("", 5),
        (None, 5),
        (True, 5),
        ("x" * 501, 5),
        ("q", True),
        ("q", 0),
        ("q", 21),
        ("q", 1.0),
    ],
)
def test_invalid_query_or_limit_does_not_encode(query, k):
    provider = fixture_provider()
    index = SemanticRetriever(documents(), provider=provider)
    with pytest.raises(RetrievalError):
        index.retrieve(query, k)
    assert len(provider.calls) == 1


def test_query_length_counts_supplied_whitespace():
    provider = fixture_provider()
    index = SemanticRetriever(documents(), provider=provider)
    assert index.retrieve("question" + " " * 492)
    with pytest.raises(RetrievalError, match="at most 500"):
        index.retrieve("question" + " " * 493)
    assert len(provider.calls) == 2


def test_invalid_provenance_rejected_before_encoding():
    provider = fixture_provider()
    provider.provenance = None
    with pytest.raises(SemanticError, match="provenance is invalid"):
        SemanticRetriever(documents(), provider=provider)
    assert provider.calls == []


def test_provenance_failure_is_safe():
    class BrokenFixtureProvider:
        @property
        def provenance(self):
            raise RuntimeError("private path")

    with pytest.raises(
        SemanticError, match="^Embedding provider provenance is unavailable.$"
    ):
        SemanticRetriever(documents(), provider=BrokenFixtureProvider())


def test_lexical_mismatch_uses_explicit_fixture_embeddings():
    docs = [Document("car", "Automobile", "repair", ())]
    provider = LookupFixtureProvider(
        {"Automobile\n\nrepair": vector(1), "vehicle": vector(1)}
    )
    assert retrieve(docs, "vehicle") == []
    hits = SemanticRetriever(docs, provider=provider).retrieve("vehicle")
    assert hits == [
        {"document_id": "car", "title": "Automobile", "rank": 1, "score": 1.0}
    ]


@pytest.mark.parametrize("at_query", [False, True])
def test_provider_exception_is_safe_and_never_an_empty_result(at_query):
    class FailingFixtureProvider(LookupFixtureProvider):
        def encode(self, texts):
            if not at_query or texts == ("q",):
                raise RuntimeError("private path or input")
            return [vector(1)]

    with pytest.raises(
        SemanticError, match="^Embedding provider encoding failed.$"
    ) as error:
        index = SemanticRetriever(
            [Document("id", "x", "y", ())], provider=FailingFixtureProvider({})
        )
        index.retrieve("q")
    assert "private" not in str(error.value)
