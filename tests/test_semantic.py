"""Independent model-free cosine retrieval and tie/error tests."""

import pytest

from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import RetrievalError
from rag_reliability_lab.semantic import SemanticError, SemanticIndex, semantic_retrieve


def doc(document_id):
    return Document(id=document_id, title=document_id, body="fictional", tags=())


class TinyProvider:
    model_id = "fixture-3d-v1"

    def encode(self, texts):
        result = []
        for text in texts:
            if "east" in text:
                result.append([1.0, 0.0, 0.0])
            elif "west" in text:
                result.append([0.0, 1.0, 0.0])
            else:
                result.append([0.0, 0.0, 1.0])
        return result


def test_cosine_ranking_and_document_id_ties():
    index = SemanticIndex(
        (doc("b"), doc("a"), doc("c")),
        ([1, 0], [1, 0], [0, 1]),
    )
    assert index.score([1, 0]) == [("a", 1.0), ("b", 1.0)]
    assert index.score([-1, 0]) == []


def test_retrieval_uses_injected_fake_encoder_without_side_effects():
    corpus = (doc("west"), doc("east"))
    result = semantic_retrieve(corpus, "east", provider=TinyProvider(), k=5)
    assert [row["document_id"] for row in result] == ["east"]
    assert result[0]["rank"] == 1
    assert result[0]["title"] == "east"
    assert result[0]["score"] == 1.0
    assert tuple(corpus) == corpus


@pytest.mark.parametrize(
    "vectors",
    [[[1]], [[0], [0]], [[1], [1, 0]], [[float("nan")], [1]]],
)
def test_reject_invalid_index_vectors(vectors):
    with pytest.raises(SemanticError):
        SemanticIndex([doc("a"), doc("b")], vectors)


def test_reject_duplicate_document_ids():
    with pytest.raises(SemanticError, match="duplicate"):
        SemanticIndex([doc("a"), doc("a")], [[1], [1]])


@pytest.mark.parametrize(
    "query,k",
    [("", 5), ("hi", 0), ("hi", True), ("hi", 21), ("x" * 501, 5)],
)
def test_input_contracts(query, k):
    with pytest.raises(RetrievalError):
        semantic_retrieve([doc("east")], query, provider=TinyProvider(), k=k)


def test_query_dimension_mismatch_rejected():
    index = SemanticIndex([doc("a")], [[1, 0]])
    with pytest.raises(SemanticError, match="dimension"):
        index.score([1])


def test_provider_errors_are_safe_retrieval_errors():
    class Failed:
        model_id = "fixture"

        def encode(self, texts):
            raise RuntimeError("secret message")

    with pytest.raises(RetrievalError) as error:
        semantic_retrieve([doc("east")], "hello", provider=Failed())
    assert "secret message" not in str(error.value)
