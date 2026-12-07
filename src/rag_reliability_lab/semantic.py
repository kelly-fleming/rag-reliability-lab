"""Local stdlib cosine retrieval with explicitly injected embedding providers."""

import math
from collections.abc import Iterable, Sequence

from rag_reliability_lab.embeddings import (
    EmbeddingError,
    EmbeddingProvenance,
    EmbeddingProvider,
    document_embedding_text,
    validate_vectors,
)
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import (
    RetrievalError,
    RetrievalResult,
    RetrieverMetadata,
    shape_results,
    validate_query,
)
from rag_reliability_lab.vector_cache import (
    DocumentVectorCache,
    document_cache_identity,
)


class SemanticError(RetrievalError):
    """Safe failure preparing or querying a semantic index."""


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    # Scaling first avoids both squared-coordinate overflow and norm underflow.
    scale = max(abs(value) for value in vector)
    scaled = tuple(value / scale for value in vector)
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return tuple(value / norm for value in scaled)


class SemanticRetriever:
    """Own one document snapshot and encode it once for reusable cosine search.

    Provider provenance is captured at construction, not read from ambient state
    on each query. No provider is selected, loaded or downloaded implicitly.
    """

    def __init__(
        self,
        corpus: Iterable[Document],
        *,
        provider: EmbeddingProvider,
        cache: DocumentVectorCache | None = None,
    ) -> None:
        try:
            documents = tuple(corpus)
        except TypeError:
            raise SemanticError("Corpus must be an iterable of documents.") from None
        if not documents:
            raise SemanticError("Corpus must contain at least one document.")
        by_id = {}
        texts = []
        for document in documents:
            if (
                not isinstance(document, Document)
                or not isinstance(document.id, str)
                or not document.id.strip()
                or not isinstance(document.title, str)
                or not isinstance(document.body, str)
            ):
                raise SemanticError(
                    "Corpus must contain documents with string IDs and text."
                )
            if document.id in by_id:
                raise SemanticError("Corpus contains duplicate document IDs.")
            by_id[document.id] = document
            texts.append(document_embedding_text(document))
        try:
            provenance = provider.provenance
        except EmbeddingError:
            raise
        except Exception:
            raise SemanticError(
                "Embedding provider provenance is unavailable."
            ) from None
        if not isinstance(provenance, EmbeddingProvenance):
            raise SemanticError("Embedding provider provenance is invalid.")
        self._provenance = provenance
        self._provider = provider
        self._documents = documents
        self._by_id = by_id
        self._corpus_fingerprint = document_cache_identity(documents, provenance)[
            "corpus_fingerprint"
        ]
        if cache is None:
            vectors = self._encode(tuple(texts))
        else:
            vectors = cache.load_or_encode(
                documents, self.provenance, lambda: self._encode(tuple(texts))
            )
        self._vectors = tuple(_unit(vector) for vector in vectors)

    @property
    def provenance(self) -> EmbeddingProvenance:
        return self._provenance

    @property
    def documents(self) -> tuple[Document, ...]:
        return self._documents

    @property
    def evaluation_metadata(self) -> RetrieverMetadata:
        return RetrieverMetadata(
            algorithm="semantic",
            algorithm_parameters={
                "similarity": "cosine",
                "positive_scores_only": True,
                "tie_breaker": "document_id",
            },
            corpus_fingerprint=self._corpus_fingerprint,
            provenance=self.provenance,
        )

    def _encode(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        try:
            output = self._provider.encode(texts)
        except EmbeddingError:
            raise
        except Exception:
            # Provider/library exceptions may contain private paths or inputs.
            raise SemanticError("Embedding provider encoding failed.") from None
        try:
            vectors = validate_vectors(
                output, count=len(texts), dimensions=self.provenance.settings.dimensions
            )
        except EmbeddingError:
            raise SemanticError(
                "Embedding provider returned invalid vectors."
            ) from None
        return vectors

    def retrieve(self, query: str, k: int = 5) -> list[RetrievalResult]:
        query = validate_query(query, k)
        query_vector = _unit(self._encode((query,))[0])
        hits = []
        for document, vector in zip(self._documents, self._vectors, strict=True):
            score = math.fsum(
                left * right for left, right in zip(vector, query_vector, strict=True)
            )
            if not math.isfinite(score):
                raise SemanticError("Cosine scoring requires finite scores.")
            score = max(-1.0, min(1.0, score))
            if score > 0:
                hits.append((document.id, score))
        hits.sort(key=lambda hit: (-hit[1], hit[0]))
        return shape_results(hits, self._by_id, k)
