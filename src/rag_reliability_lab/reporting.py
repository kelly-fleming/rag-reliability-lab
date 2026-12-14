"""Deterministic JSON report schemas 1 (BM25), 2 (semantic), and 3 (hybrid).

Top-level fields are schema_version="1", dataset_name="synthetic-cloud-ops-v1",
algorithm="bm25", algorithm_parameters={k1,b}, k, doc_count, query_count,
aggregate, and per_query. Aggregate contains precision_at_k, recall_at_k, and
mrr_at_k. Each per_query row contains query_id, question, relevant_document_ids,
results (document_id, title, rank, score), and metrics (precision_at_k,
recall_at_k, reciprocal_rank_at_k). Query/result/gold order follows evaluation.

Semantic reports retain these metric/row fields and add corpus_fingerprint and
embedding_provenance from the evaluated index, with algorithm="semantic" and
its captured cosine parameters. Provenance includes provider_kind to distinguish
test fixtures, settings, adapter_version and runtime_versions.

Hybrid reports use algorithm="hybrid", fusion parameters, both component
parameter sets, and the same corpus and embedding provenance fields.

Object keys are sorted, indentation is two spaces, Unicode is JSON-escaped,
and the string ends with one LF. Finite floats are emitted without rounding or
string conversion; NaN/Infinity are rejected. No timestamps, host paths, random
IDs, or environment metadata are added. Text from the supplied dataset remains
dataset content. Only named schema fields are serialized.
"""

import json
import math
import re

from rag_reliability_lab.bm25 import DEFAULT_B, DEFAULT_K1
from rag_reliability_lab.embeddings import EmbeddingProvenance
from rag_reliability_lab.evaluation import EvaluationResult
from rag_reliability_lab.hybrid import fusion_parameters
from rag_reliability_lab.retrieval import ALGORITHMS, AlgorithmParameters
from rag_reliability_lab.vector_cache import provenance_metadata


class ReportingError(ValueError):
    """A safe failure serializing the supplied evaluation result."""


def _bm25_parameters(parameters: object) -> AlgorithmParameters:
    if not isinstance(parameters, dict) or set(parameters) != {"k1", "b"}:
        raise ReportingError("Invalid BM25 report parameters.")
    for value in parameters.values():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ReportingError("Invalid BM25 report parameters.")
    if parameters["k1"] <= 0 or not 0 <= parameters["b"] <= 1:
        raise ReportingError("Invalid BM25 report parameters.")
    return dict(parameters)


def _fixed_parameters(
    parameters: object, expected: AlgorithmParameters
) -> AlgorithmParameters:
    if json.dumps(parameters, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True
    ):
        raise ReportingError("Invalid report parameters.")
    return expected


def serialize_report(evaluation: EvaluationResult) -> str:
    """Serialize captured evaluation data without resource or environment lookups.

    This formats supplied evaluation data; it neither runs a benchmark nor
    recomputes scores. CLI and API callers can use the same string contract.
    """
    try:
        metadata = evaluation.get("retrieval_metadata")
        if metadata is None and "retrieval_metadata" in evaluation:
            raise ReportingError("Invalid retrieval metadata.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ReportingError("Invalid retrieval metadata.")
        algorithm = metadata["algorithm"] if metadata is not None else "bm25"
        if algorithm not in ALGORITHMS:
            raise ReportingError("Unsupported report algorithm.")
        report = {
            "schema_version": "1",
            "dataset_name": "synthetic-cloud-ops-v1",
            "algorithm": "bm25",
            "algorithm_parameters": {"k1": DEFAULT_K1, "b": DEFAULT_B},
            "k": evaluation["k"],
            "doc_count": evaluation["doc_count"],
            "query_count": evaluation["query_count"],
            "aggregate": {
                name: evaluation["aggregate"][name]
                for name in ("precision_at_k", "recall_at_k", "mrr_at_k")
            },
            "per_query": [
                {
                    "query_id": row["query_id"],
                    "question": row["question"],
                    "relevant_document_ids": list(row["relevant_document_ids"]),
                    "results": [
                        {
                            name: hit[name]
                            for name in ("document_id", "title", "rank", "score")
                        }
                        for hit in row["results"]
                    ],
                    "metrics": {
                        name: row["metrics"][name]
                        for name in (
                            "precision_at_k",
                            "recall_at_k",
                            "reciprocal_rank_at_k",
                        )
                    },
                }
                for row in evaluation["per_query"]
            ],
        }
        if algorithm != "bm25":
            cosine_parameters = {
                "similarity": "cosine",
                "positive_scores_only": True,
                "tie_breaker": "document_id",
            }
            hybrid = algorithm == "hybrid"
            parameters = _fixed_parameters(
                metadata["algorithm_parameters"],
                fusion_parameters() if hybrid else cosine_parameters,
            )
            if hybrid:
                components = metadata["component_parameters"]
                if not isinstance(components, dict) or set(components) != {
                    "bm25",
                    "semantic",
                }:
                    raise ReportingError("Invalid hybrid component parameters.")
                report["component_parameters"] = {
                    "bm25": _bm25_parameters(components["bm25"]),
                    "semantic": _fixed_parameters(
                        components["semantic"], cosine_parameters
                    ),
                }
            fingerprint = metadata["corpus_fingerprint"]
            if (
                not isinstance(fingerprint, str)
                or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None
            ):
                raise ReportingError("Invalid corpus fingerprint.")
            provenance = metadata["provenance"]
            if (
                not isinstance(provenance, EmbeddingProvenance)
                or not provenance.runtime_versions
            ):
                raise ReportingError("Missing or invalid embedding provenance.")
            report.update(
                schema_version="3" if hybrid else "2",
                algorithm=algorithm,
                algorithm_parameters=parameters,
                corpus_fingerprint=fingerprint,
                embedding_provenance=provenance_metadata(provenance),
            )
        elif metadata is not None:
            report["algorithm_parameters"] = _bm25_parameters(
                metadata["algorithm_parameters"]
            )
        return json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise ReportingError(
            "Cannot serialize evaluation report; required fields must be "
            "JSON-compatible and numbers finite."
        ) from None
