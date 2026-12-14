"""Reciprocal rank fusion over prepared BM25 and semantic indexes."""

from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import (
    AlgorithmParameters,
    PreparedRetriever,
    RetrievalError,
    RetrievalResult,
    RetrieverMetadata,
    shape_results,
    validate_query,
)

RRF_RANK_CONSTANT = 60
RRF_CANDIDATE_DEPTH = 20


def fusion_parameters() -> AlgorithmParameters:
    return {
        "fusion": "rrf",
        "rank_constant": RRF_RANK_CONSTANT,
        "candidate_depth": RRF_CANDIDATE_DEPTH,
        "tie_breaker": "document_id",
    }


class HybridRetriever:
    """Reuse two indexes over the same ordered documents."""

    def __init__(self, bm25: PreparedRetriever, semantic: PreparedRetriever) -> None:
        if bm25.documents != semantic.documents:
            raise RetrievalError("Hybrid indexes must use the same ordered corpus.")
        self._bm25 = bm25
        self._semantic = semantic
        self._documents = bm25.documents
        self._by_id = {document.id: document for document in self._documents}

    @property
    def documents(self) -> tuple[Document, ...]:
        return self._documents

    @property
    def evaluation_metadata(self) -> RetrieverMetadata:
        bm25 = self._bm25.evaluation_metadata
        semantic = self._semantic.evaluation_metadata
        return RetrieverMetadata(
            algorithm="hybrid",
            algorithm_parameters=fusion_parameters(),
            component_parameters={
                "bm25": bm25["algorithm_parameters"],
                "semantic": semantic["algorithm_parameters"],
            },
            corpus_fingerprint=semantic["corpus_fingerprint"],
            provenance=semantic["provenance"],
        )

    def retrieve(self, query: str, k: int = 5) -> list[RetrievalResult]:
        query = validate_query(query, k)
        scores: dict[str, float] = {}
        for index in (self._bm25, self._semantic):
            hits = index.retrieve(query, k=RRF_CANDIDATE_DEPTH)
            for rank, hit in enumerate(hits, start=1):
                document_id = hit["document_id"]
                scores[document_id] = scores.get(document_id, 0.0) + 1.0 / (
                    RRF_RANK_CONSTANT + rank
                )
        ranked = sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))
        return shape_results(ranked, self._by_id, k)
