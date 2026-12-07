"""Shared local semantic fixtures and network denial for semantic-path tests."""

import json
import socket
import threading
from pathlib import Path

import pytest

from rag_reliability_lab.embeddings import EmbeddingProvenance, EmbeddingSettings
from rag_reliability_lab.model_preparation import prepare_model

SEMANTIC_TEST_MODULES = {
    "test_embeddings",
    "test_model_preparation",
    "test_sentence_transformer_adapter",
    "test_vector_cache",
    "test_semantic",
    "test_runtime",
    "test_evaluation_semantic",
    "test_reporting_semantic",
    "test_cli_semantic",
    "test_api_semantic",
    "test_semantic_end_to_end",
}


@pytest.fixture
def deny_network(monkeypatch):
    """Reject network connections/DNS while allowing in-process ASGI transport."""
    local = threading.local()
    original_socketpair = socket.socketpair
    denied = []

    def guard(original):
        def guarded(*args, **kwargs):
            if getattr(local, "creating_socketpair", False):
                return original(*args, **kwargs)
            denied.append(original.__name__)
            raise AssertionError(
                "Network access is forbidden in semantic regression tests"
            )

        return guarded

    def local_socketpair(*args, **kwargs):
        # Asyncio uses this for wakeups. Windows may implement the stdlib pair
        # through loopback sockets; permit only that synchronous stdlib call.
        previous = getattr(local, "creating_socketpair", False)
        local.creating_socketpair = True
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            local.creating_socketpair = previous

    for name in ("connect", "connect_ex", "bind", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            monkeypatch.setattr(
                socket.socket, name, guard(getattr(socket.socket, name))
            )
    for name in (
        "create_connection",
        "getaddrinfo",
        "gethostbyname",
        "gethostbyname_ex",
        "gethostbyaddr",
        "getnameinfo",
    ):
        monkeypatch.setattr(socket, name, guard(getattr(socket, name)))
    monkeypatch.setattr(socket, "socketpair", local_socketpair)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    yield denied
    # Domain error wrappers must not hide an accidental network attempt.
    assert not denied, f"Forbidden network operations attempted: {denied}"


@pytest.fixture(autouse=True)
def semantic_network_guard(request):
    if request.module.__name__.rsplit(".", 1)[-1] in SEMANTIC_TEST_MODULES:
        request.getfixturevalue("deny_network")


class FixtureEmbeddingProvider:
    """Independent two-axis fixture vectors padded to the fixed provider shape."""

    provenance = EmbeddingProvenance(
        EmbeddingSettings(), "test-fixture", "shared-fixture-v1", (("fixture", "1"),)
    )

    def __init__(self, model_dir):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        vectors = {
            "Car\n\nrepair": (1.0, 0.0),
            "Auto\n\nservice": (1.0, 0.0),
            "Route\n\nnetwork": (0.0, 1.0),
            "vehicle": (1.0, 0.0),
            "routing": (0.0, 1.0),
            "no hits": (-1.0, -1.0),
        }
        return [list(vectors[text]) + [0.0] * 382 for text in texts]


@pytest.fixture
def semantic_provider_factory():
    providers = []

    def factory(model_dir):
        provider = FixtureEmbeddingProvider(model_dir)
        providers.append(provider)
        return provider

    return factory, providers


@pytest.fixture
def semantic_resources(tmp_path, deny_network):
    data = tmp_path / "fixtures"
    data.mkdir()
    documents = [
        {"id": "doc-002", "title": "Auto", "body": "service", "tags": []},
        {"id": "doc-001", "title": "Car", "body": "repair", "tags": []},
        {"id": "doc-003", "title": "Route", "body": "network", "tags": []},
    ]
    queries = [
        {
            "id": "q-003",
            "question": "vehicle",
            "relevant_document_ids": ["doc-001", "doc-003"],
        },
        {"id": "q-001", "question": "no hits", "relevant_document_ids": ["doc-002"]},
        {"id": "q-002", "question": "routing", "relevant_document_ids": ["doc-003"]},
    ]
    for name, records in (
        ("documents.json", documents),
        ("evaluation_queries.json", queries),
    ):
        (data / name).write_text(json.dumps(records), encoding="utf-8")

    def download(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic model fixture")
        return str(path)

    model = tmp_path / "model"
    prepare_model(model, downloader=download)
    return data, model, tmp_path / "cache"
