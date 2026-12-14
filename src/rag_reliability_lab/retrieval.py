"""Shared retrieval service for evaluation, CLI, and HTTP callers."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, get_args

from rag_reliability_lab.bm25 import BM25Error, BM25Index
from rag_reliability_lab.models import Document

if TYPE_CHECKING:
    from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingProvider
    from rag_reliability_lab.runtime import RetrievalConfiguration

Algorithm = Literal["bm25", "semantic", "hybrid"]
ALGORITHMS = get_args(Algorithm)
AlgorithmParameters = dict[str, float | str | bool]


class RetrievalError(ValueError):
    """A safe expected failure validating retrieval input or scoring a corpus."""


class RetrievalResult(TypedDict):
    """JSON-compatible result; full document bodies are deliberately omitted."""

    document_id: str
    title: str
    rank: int
    score: float


class RetrieverMetadata(TypedDict):
    algorithm: str
    algorithm_parameters: AlgorithmParameters
    component_parameters: NotRequired[dict[str, AlgorithmParameters]]
    provenance: NotRequired[EmbeddingProvenance]
    corpus_fingerprint: NotRequired[str]


class PreparedRetriever(Protocol):
    """Owned index reused across queries, returning body-free ranked results.

    Implementations enforce retrieval query/k limits and raise RetrievalError
    for expected failures. Document preparation occurs before query retrieval.
    """

    def retrieve(self, query: str, k: int = 5) -> list[RetrievalResult]: ...

    @property
    def documents(self) -> tuple[Document, ...]: ...

    @property
    def evaluation_metadata(self) -> RetrieverMetadata: ...


def validate_query(query: str, k: int = 5) -> str:
    """Validate service limits before preparation and return stripped query text.

    The length limit counts supplied characters, including outer whitespace.
    """
    if not isinstance(query, str):
        raise RetrievalError("Query must be a string.")
    if not query.strip():
        raise RetrievalError("Query must not be empty or whitespace only.")
    if len(query) > 500:
        raise RetrievalError("Query must be at most 500 characters.")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise RetrievalError("k must be an integer between 1 and 20.")
    return query.strip()


def shape_results(
    hits: Iterable[tuple[str, float]], by_id: Mapping[str, Document], k: int
) -> list[RetrievalResult]:
    """Shape already ranked positive hits without copying document bodies.

    Ranking and positive-score filtering belong to the index. Invalid scores
    fail rather than becoming artificial no-hit results. Callers validate k.
    """
    results: list[RetrievalResult] = []
    for document_id, score in hits:
        if len(results) == k:
            break
        if not math.isfinite(score) or score <= 0:
            raise RetrievalError("Retrieval requires finite positive scores.")
        results.append(
            RetrievalResult(
                document_id=document_id,
                title=by_id[document_id].title,
                rank=len(results) + 1,
                score=float(score),
            )
        )
    return results


class BM25Retriever:
    """Prepare once and reuse an owned corpus snapshot for multiple queries.

    Document values are immutable. The index and title lookup share exactly the
    same snapshot; changes to the caller's collection cannot alter this index.
    Each query returns fresh dictionaries owned by that call.
    """

    def __init__(self, corpus: Iterable[Document]) -> None:
        try:
            documents = tuple(corpus)
        except TypeError:
            raise RetrievalError("Corpus must be an iterable of documents.") from None
        try:
            self._index = BM25Index(documents)
        except BM25Error as error:
            raise RetrievalError(str(error)) from None
        self._by_id = {document.id: document for document in documents}
        self._documents = documents

    @property
    def documents(self) -> tuple[Document, ...]:
        return self._documents

    @property
    def evaluation_metadata(self) -> RetrieverMetadata:
        return RetrieverMetadata(
            algorithm="bm25",
            algorithm_parameters={"k1": self._index.k1, "b": self._index.b},
        )

    def retrieve(self, query: str, k: int = 5) -> list[RetrievalResult]:
        query = validate_query(query, k)
        try:
            hits = self._index.score(query)
        except BM25Error as error:
            raise RetrievalError(str(error)) from None
        return shape_results(hits, self._by_id, k)


def prepare_retriever(
    corpus: Iterable[Document],
    *,
    algorithm: str = "bm25",
    retriever_factory: Callable[[Iterable[Document]], PreparedRetriever] | None = None,
    configuration: RetrievalConfiguration | None = None,
    provider_factory: Callable[[Path], EmbeddingProvider] | None = None,
    fixture_dirs: Sequence[Path | str] = (),
) -> PreparedRetriever:
    """Explicit selection and injection boundary; no implicit fallback.

    A supplied factory owns preparation and must honor PreparedRetriever's safe
    failure and result contracts. It is called once with the supplied corpus.
    The full retriever factory is a BM25 customization seam. Semantic and hybrid
    retrieval use provider_factory and retain the model/cache safeguards.
    """
    from rag_reliability_lab.runtime import build_retriever, select_configuration

    config = select_configuration(algorithm, configuration)
    if retriever_factory is None:
        return build_retriever(
            corpus,
            configuration=config,
            provider_factory=provider_factory,
            fixture_dirs=fixture_dirs,
        )
    if config.algorithm != "bm25" or provider_factory is not None:
        raise RetrievalError(
            "A retriever factory cannot override semantic selection or hybrid retrieval."
        )
    if not callable(retriever_factory):
        raise RetrievalError("Retriever factory must be callable.")
    retriever = retriever_factory(corpus)
    if not callable(getattr(retriever, "retrieve", None)):
        raise RetrievalError("Retriever factory must return a prepared retriever.")
    return retriever


def retrieve(
    corpus: Iterable[Document],
    query: str,
    k: int = 5,
    *,
    algorithm: str = "bm25",
    retriever_factory: Callable[[Iterable[Document]], PreparedRetriever] | None = None,
    configuration: RetrievalConfiguration | None = None,
    provider_factory: Callable[[Path], EmbeddingProvider] | None = None,
    fixture_dirs: Sequence[Path | str] = (),
) -> list[RetrievalResult]:
    """Return up to k positive hits, using BM25 by default.

    Nonblank tokenless or unmatched queries return an empty list, without
    zero-score padding. Validate before constructing the selected index. For
    repeated queries, call prepare_retriever once and reuse its retrieve method.
    BM25 performs no resource I/O. Semantic and hybrid load prepared local
    resources and write document vectors only when a cache is explicitly set.
    Retrieval uses only local resources.
    """
    query = validate_query(query, k)
    retriever = prepare_retriever(
        corpus,
        algorithm=algorithm,
        retriever_factory=retriever_factory,
        configuration=configuration,
        provider_factory=provider_factory,
        fixture_dirs=fixture_dirs,
    )
    return retriever.retrieve(query, k=k)
