"""Schema-2 contracts use labeled test fixtures, never real-model output."""

import copy
import json

import pytest

from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingSettings
from rag_reliability_lab.evaluation import evaluate
from rag_reliability_lab.models import Document, EvaluationQuery
from rag_reliability_lab.reporting import ReportingError, serialize_report
from rag_reliability_lab.semantic import SemanticRetriever


def fake_evaluation():
    class ReportFixtureProvider:
        provenance = EmbeddingProvenance(
            EmbeddingSettings(),
            "test-fixture",
            "report-fixture-v9",
            (("z-fixture", "2"), ("a-fixture", "7")),
        )

        def encode(self, texts):
            return [[1.0] + [0.0] * 383 for text in texts]

    docs = [Document("a", "Automobile", "repair", ())]
    index = SemanticRetriever(docs, provider=ReportFixtureProvider())
    return evaluate(
        docs,
        [EvaluationQuery("q-001", "vehicle", ("a",))],
        2,
        prepared_retriever=index,
    )


@pytest.fixture
def result():
    return fake_evaluation()


def test_schema_two_exact_fields_and_actual_index_provenance(result):
    report = json.loads(serialize_report(result))
    assert set(report) == {
        "schema_version",
        "dataset_name",
        "algorithm",
        "algorithm_parameters",
        "k",
        "doc_count",
        "query_count",
        "aggregate",
        "per_query",
        "corpus_fingerprint",
        "embedding_provenance",
    }
    assert report["schema_version"] == "2"
    assert report["algorithm"] == "semantic"
    assert report["dataset_name"] == "synthetic-cloud-ops-v1"
    assert report["algorithm_parameters"] == {
        "similarity": "cosine",
        "positive_scores_only": True,
        "tie_breaker": "document_id",
    }
    assert (
        report["corpus_fingerprint"]
        == result["retrieval_metadata"]["corpus_fingerprint"]
    )
    assert report["embedding_provenance"] == {
        "provider_kind": "test-fixture",
        "adapter_version": "report-fixture-v9",
        "runtime_versions": [["a-fixture", "7"], ["z-fixture", "2"]],
        "settings": {
            "model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "backend": "cpu",
            "dtype": "float32",
            "batch_size": 8,
            "dimensions": 384,
            "max_sequence_length": 256,
            "normalize": True,
            "prompt": None,
            "trust_remote_code": False,
            "text_recipe_version": "title-body-v1",
        },
    }
    for field in ("k", "doc_count", "query_count", "aggregate", "per_query"):
        assert report[field] == result[field]


def test_default_schema_one_bytes_preserved_with_captured_metadata():
    docs = [Document("a", "Title", "body", ())]
    report = evaluate(docs, [EvaluationQuery("q-001", "body", ("a",))])
    without_metadata = copy.deepcopy(report)
    del without_metadata["retrieval_metadata"]
    assert serialize_report(report) == serialize_report(without_metadata)
    assert json.loads(serialize_report(report))["schema_version"] == "1"


def test_fake_reports_repeat_exactly_and_do_not_mutate_inputs(result):
    before = copy.deepcopy(result)
    first = serialize_report(result)
    assert first.encode("utf-8") == serialize_report(fake_evaluation()).encode("utf-8")
    assert result == before
    assert first.endswith("\n") and not first.endswith("\n\n")
    assert (
        first
        == json.dumps(json.loads(first), sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    reordered = dict(reversed(list(result.items())))
    reordered["retrieval_metadata"] = dict(
        reversed(list(result["retrieval_metadata"].items()))
    )
    assert serialize_report(reordered) == first


@pytest.mark.parametrize(
    "field", ["provenance", "corpus_fingerprint", "algorithm_parameters", "algorithm"]
)
def test_missing_semantic_metadata_rejected(result, field):
    del result["retrieval_metadata"][field]
    with pytest.raises(ReportingError):
        serialize_report(result)


@pytest.mark.parametrize(
    "field,value",
    [
        ("provenance", None),
        ("provenance", {}),
        ("corpus_fingerprint", None),
        ("corpus_fingerprint", "../private"),
        ("corpus_fingerprint", "z" * 64),
        ("algorithm", "unknown"),
        ("algorithm_parameters", None),
        ("algorithm_parameters", {}),
        ("algorithm_parameters", {"similarity": "dot"}),
    ],
)
def test_invalid_semantic_metadata_rejected(result, field, value):
    result["retrieval_metadata"][field] = value
    with pytest.raises(ReportingError):
        serialize_report(result)


@pytest.mark.parametrize(
    "damage", ["settings", "runtime", "missing-runtime", "adapter"]
)
def test_provenance_is_revalidated_not_only_type_checked(result, damage):
    provenance = result["retrieval_metadata"]["provenance"]
    # Simulate corrupted/deserialized objects bypassing dataclass construction.
    if damage == "settings":
        object.__setattr__(provenance.settings, "dimensions", 2)
    elif damage == "runtime":
        object.__setattr__(
            provenance, "runtime_versions", (("fixture", "/private/path"),)
        )
    elif damage == "missing-runtime":
        object.__setattr__(provenance, "runtime_versions", ())
    else:
        object.__setattr__(provenance, "adapter_version", "")
    with pytest.raises(ReportingError):
        serialize_report(result)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("location", ["aggregate", "metrics", "score", "parameters"])
def test_semantic_nonfinite_numbers_rejected(result, value, location):
    if location == "aggregate":
        result["aggregate"]["mrr_at_k"] = value
    elif location == "metrics":
        result["per_query"][0]["metrics"]["recall_at_k"] = value
    elif location == "score":
        result["per_query"][0]["results"][0]["score"] = value
    else:
        result["retrieval_metadata"]["algorithm_parameters"]["positive_scores_only"] = (
            value
        )
    with pytest.raises(ReportingError):
        serialize_report(result)


def test_reports_ignore_incidental_state_and_environment(result, monkeypatch):
    marker = "private-report-marker"
    monkeypatch.setenv("REPORT_SECRET", marker)
    result["absolute_path"] = marker
    result["retrieval_metadata"]["cache_hit"] = marker
    result["retrieval_metadata"]["query_vectors"] = [marker]
    result["retrieval_metadata"]["timestamp"] = marker
    result["per_query"][0]["results"][0]["body"] = marker
    serialized = serialize_report(result)
    assert marker not in serialized
    for key in (
        "absolute_path",
        "cache_hit",
        "query_vectors",
        "timestamp",
        "environment",
    ):
        assert key not in serialized
