"""Offline fake-vector parity across prepared retrieval, reports and interfaces."""

import builtins
import json
import socket
import sys

import pytest
from fastapi.testclient import TestClient

from rag_reliability_lab import api, cli
from rag_reliability_lab.dataset import load_dataset
from rag_reliability_lab.evaluation import evaluate
from rag_reliability_lab.reporting import serialize_report
from rag_reliability_lab.retrieval import prepare_retriever
from rag_reliability_lab.runtime import RetrievalConfiguration

OPTIONAL_MODULES = {
    "torch",
    "numpy",
    "sentence_transformers",
    "transformers",
    "huggingface_hub",
    "tokenizers",
    "safetensors",
}


@pytest.fixture
def no_optional_imports(monkeypatch):
    original = builtins.__import__
    attempted = []

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in OPTIONAL_MODULES:
            attempted.append(name)
            raise AssertionError("Fake-provider path attempted an optional ML import")
        return original(name, *args, **kwargs)

    for name in OPTIONAL_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(builtins, "__import__", guarded)
    return attempted


def test_prepared_cache_and_cli_api_report_parity(
    semantic_resources,
    semantic_provider_factory,
    no_optional_imports,
    capsys,
):
    data, model, cache = semantic_resources
    factory, providers = semantic_provider_factory
    documents, queries = load_dataset(data)
    before = {
        path: path.read_bytes()
        for folder in (data, model)
        for path in folder.rglob("*")
        if path.is_file()
    }
    config = RetrievalConfiguration(
        algorithm="semantic", model_dir=model, cache_dir=cache
    )
    assert not cache.exists()
    reports = []
    for cold in (True, False):
        index = prepare_retriever(
            documents,
            configuration=config,
            provider_factory=factory,
            fixture_dirs=(data,),
        )
        provider = providers[-1]
        assert len(provider.calls) == (1 if cold else 0)
        hits = index.retrieve("vehicle", k=2)
        assert [hit["document_id"] for hit in hits] == ["doc-001", "doc-002"]
        assert [hit["score"] for hit in hits] == [1.0, 1.0]
        result = evaluate(documents, queries, k=2, prepared_retriever=index)
        assert [row["query_id"] for row in result["per_query"]] == [
            "q-003",
            "q-001",
            "q-002",
        ]
        assert [row["results"] for row in result["per_query"]][1] == []
        assert result["aggregate"] == {
            "precision_at_k": 1 / 3,
            "recall_at_k": 0.5,
            "mrr_at_k": 2 / 3,
        }
        assert len(provider.calls) == (5 if cold else 4)
        reports.append(serialize_report(result))
    assert reports[0] == reports[1]
    assert len(list(cache.glob("*.json"))) == 1
    expected = json.loads(reports[0])
    assert expected["schema_version"] == "2"
    assert expected["embedding_provenance"]["provider_kind"] == "test-fixture"
    assert "query_vectors" not in reports[0]

    args = [
        "--data-dir",
        str(data),
        "--algorithm",
        "semantic",
        "--model-dir",
        str(model),
        "--cache-dir",
        str(cache),
        "--k",
        "2",
    ]
    assert cli.main(["evaluate", *args], provider_factory=factory) == 0
    assert capsys.readouterr().out == reports[0]
    assert len(providers[-1].calls) == 3
    assert (
        cli.main(["retrieve", *args, "--query", "vehicle"], provider_factory=factory)
        == 0
    )
    assert json.loads(capsys.readouterr().out) == hits
    assert len(providers[-1].calls) == 1

    with TestClient(
        api.create_app(
            data,
            semantic_configuration=config,
            provider_factory=factory,
        )
    ) as client:
        response = client.post("/evaluate", json={"algorithm": "semantic", "k": 2})
        assert response.status_code == 200
        assert response.text == reports[0]
        assert len(providers[-1].calls) == 3
        response = client.post(
            "/retrieve", json={"algorithm": "semantic", "query": "vehicle", "k": 2}
        )
        assert response.status_code == 200
        assert response.json() == hits
        assert len(providers[-1].calls) == 1
    assert len(providers) == 6
    assert no_optional_imports == []
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_disabled_cache_uses_shared_provider_without_optional_imports(
    semantic_resources,
    semantic_provider_factory,
    no_optional_imports,
):
    data, model, cache = semantic_resources
    factory, providers = semantic_provider_factory
    documents, queries = load_dataset(data)
    result = evaluate(
        documents,
        queries,
        k=2,
        configuration=RetrievalConfiguration(algorithm="semantic", model_dir=model),
        provider_factory=factory,
        fixture_dirs=(data,),
    )
    assert len(providers) == 1 and len(providers[0].calls) == 4
    assert json.loads(serialize_report(result))["algorithm"] == "semantic"
    assert not cache.exists()
    assert no_optional_imports == []


def test_missing_extra_fails_without_loading_optional_modules(
    semantic_resources,
    monkeypatch,
    capsys,
):
    from rag_reliability_lab import sentence_transformer_adapter as adapter

    data, model, cache = semantic_resources
    for name in OPTIONAL_MODULES:
        monkeypatch.setitem(sys.modules, name, None)

    def missing(name):
        raise adapter.metadata.PackageNotFoundError("private dependency details")

    monkeypatch.setattr(adapter.metadata, "version", missing)
    assert (
        cli.main(
            [
                "retrieve",
                "--query",
                "vehicle",
                "--data-dir",
                str(data),
                "--algorithm",
                "semantic",
                "--model-dir",
                str(model),
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "install the semantic extra" in captured.err
    assert "private" not in captured.err
    with TestClient(
        api.create_app(
            data,
            semantic_configuration=RetrievalConfiguration(
                algorithm="semantic", model_dir=model
            ),
        )
    ) as client:
        response = client.post("/evaluate", json={"algorithm": "semantic"})
        assert response.status_code == 503
        assert response.json() == {"detail": "Semantic retrieval is unavailable."}
    assert not cache.exists()


def test_network_denial_rejects_dns_connections_and_datagrams(deny_network):
    first, second = socket.socketpair()
    try:
        first.sendall(b"wake")
        assert second.recv(4) == b"wake"
    finally:
        first.close()
        second.close()
    with pytest.raises(AssertionError, match="Network access is forbidden"):
        socket.getaddrinfo("example.invalid", 443)
    with socket.socket() as connection:
        with pytest.raises(AssertionError, match="Network access is forbidden"):
            connection.connect(("127.0.0.1", 1))
        with pytest.raises(AssertionError, match="Network access is forbidden"):
            connection.connect_ex(("127.0.0.1", 1))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram:
        with pytest.raises(AssertionError, match="Network access is forbidden"):
            datagram.sendto(b"fixture", ("127.0.0.1", 1))
    assert deny_network == ["getaddrinfo", "connect", "connect_ex", "sendto"]
    deny_network.clear()  # These four deliberate probes were asserted above.
