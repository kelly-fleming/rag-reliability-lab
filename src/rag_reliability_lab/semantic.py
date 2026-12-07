"""Deterministic in-memory cosine ranking with an explicit local embedding provider.

No implicit model download, cloud integration, side effects on import or vector
storage. Similarities <= 0 are omitted; exact ties break on document ID.
"""

import math
from collections.abc import Iterable, Sequence

from rag_reliability_lab.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    encode_validated,
    validate_vector,
)
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import RetrievalError, RetrievalResult


class SemanticError(ValueError):
    """Safe semantic-index construction or scoring failure."""


class SemanticIndex:
    """Read-only cosine index from a snapshot of documents and finite vectors."""

    def __init__(
        self, corpus: Iterable[Document], vectors: Sequence[Sequence[float]]
    ) -> None:
        try:
            documents = tuple(corpus)
        except TypeError:
            raise SemanticError("Corpus must be iterable.") from None
        if not documents:
            raise SemanticError("Corpus must contain documents.")
        if any(
            not isinstance(doc, Document)
            or not isinstance(doc.id, str)
            or not doc.id.strip()
            or not isinstance(doc.title, str)
            or not isinstance(doc.body, str)
            for doc in documents
        ):
            raise SemanticError("Corpus must contain valid documents.")
        if len({doc.id for doc in documents}) != len(documents):
            raise SemanticError("Corpus contains duplicate document IDs.")
        if isinstance(vectors, (str, bytes)) or not isinstance(vectors, Sequence):
            raise SemanticError("Document vectors must be a sequence.")
        if len(vectors) != len(documents):
            raise SemanticError("Document/vector count mismatch.")
        try:
            dimension = None
            validated = []
            for vector in vectors:
                values = validate_vector(vector, dimension=dimension)
                dimension = len(values)
                validated.append(values)
        except EmbeddingError as error:
            raise SemanticError(str(error)) from None
        self._documents = documents
        self._vectors = tuple(validated)
        self._dimension = dimension
        self._norms = tuple(math.hypot(*v) for v in validated)

    def score(self, query_vector: Sequence[float]) -> list[tuple[str, float]]:
        """Return positive cosine matches, sorted by score then document ID."""
        try:
            query = validate_vector(query_vector, dimension=self._dimension)
        except EmbeddingError as error:
            raise SemanticError(str(error)) from None
        query_norm = math.hypot(*query)
        results = []
        for doc, vector, norm in zip(
            self._documents, self._vectors, self._norms, strict=True
        ):
            try:
                score = math.fsum(
                    (left / norm) * (right / query_norm)
                    for left, right in zip(vector, query, strict=True)
                )
            except (ValueError, OverflowError):
                raise SemanticError("Cosine score exceeds the finite range.") from None
            if not math.isfinite(score):
                raise SemanticError("Cosine score exceeds the finite range.")
            if score > 0:
                results.append((doc.id, min(score, 1.0)))
        return sorted(results, key=lambda item: (-item[1], item[0]))


def semantic_retrieve(
    corpus: Iterable[Document],
    query: str,
    *,
    provider: EmbeddingProvider,
    k: int = 5,
) -> list[RetrievalResult]:
    """Retrieve using an explicitly injected provider; BM25 remains the default elsewhere."""
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("Query must not be empty or whitespace only.")
    if len(query) > 500:
        raise RetrievalError("Query must be at most 500 characters.")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise RetrievalError("k must be an integer between 1 and 20.")
    try:
        docs = tuple(corpus)
        if not docs or any(not isinstance(d, Document) for d in docs):
            raise SemanticError("Corpus must contain valid documents.")
        vectors = encode_validated(
            provider, [d.title + "\n" + d.body for d in docs] + [query.strip()]
        )
        index = SemanticIndex(docs, vectors[:-1])
        ranking = index.score(vectors[-1])
    except (EmbeddingError, SemanticError) as error:
        raise RetrievalError(str(error)) from None
    by_id = {doc.id: doc for doc in docs}
    return [
        RetrievalResult(
            document_id=document_id,
            title=by_id[document_id].title,
            rank=rank,
            score=score,
        )
        for rank, (document_id, score) in enumerate(ranking[:k], start=1)
    ]
