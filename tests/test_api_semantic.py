"""Server-owned semantic selection with local fixture embeddings only."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_reliability_lab import api, cli, model_preparation
from rag_reliability_lab.embeddings import (
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
)
from rag_reliability_lab.runtime import RetrievalConfiguration


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("RAG_LAB_MODEL_DIR", raising=False)
    monkeypatch.delenv("RAG_LAB_CACHE_DIR", raising=False)


@pytest.fixture
def resources(tmp_path):
    data = tmp_path / "fixtures"
    data.mkdir()
    (data / "documents.json").write_text(
        json.dumps(
            [
                {"id": "doc-001", "title": "Backup", "body": "retention", "tags": []},
                {"id": "doc-002", "title": "Route", "body": "network", "tags": []},
            ]
        ),
        encoding="utf-8",
    )
    (data / "evaluation_queries.json").write_text(
        json.dumps(
            [
                {
                    "id": "q-001",
                    "question": "backup",
                    "relevant_document_ids": ["doc-001"],
                },
                {
                    "id": "q-002",
                    "question": "route",
                    "relevant_document_ids": ["doc-002"],
                },
            ]
        ),
        encoding="utf-8",
    )

    def download(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        return str(path)

    model = tmp_path / "model"
    model_preparation.prepare_model(model, downloader=download)
    return data, model


class Provider:
    provenance = EmbeddingProvenance(
        EmbeddingSettings(),
        "test-fixture",
        "api-fixture-v1",
        (("fixture", "1"),),
    )

    def __init__(self, path):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [
            ([1.0, 0.0] if text in ("Backup\n\nretention", "backup") else [0.0, 1.0])
            + [0.0] * 382
            for text in texts
        ]


def configuration(model):
    return RetrievalConfiguration(algorithm="semantic", model_dir=model)


def test_fake_semantic_cli_parity_and_one_provider_per_batch(
    resources, capsys, monkeypatch
):
    data, model = resources
    providers = []

    def factory(path):
        assert path == model
        provider = Provider(path)
        providers.append(provider)
        return provider

    def forbidden(*args, **kwargs):
        raise AssertionError("Requests must never prepare or download a model")

    monkeypatch.setattr(model_preparation, "prepare_model", forbidden)
    monkeypatch.setattr(model_preparation, "_download_file", forbidden)
    with TestClient(
        api.create_app(
            data,
            semantic_configuration=configuration(model),
            provider_factory=factory,
        )
    ) as client:
        for command, payload in (
            ("retrieve", {"query": "backup", "k": 2, "algorithm": "semantic"}),
            ("evaluate", {"k": 2, "algorithm": "semantic"}),
        ):
            response = client.post("/" + command, json=payload)
            assert response.status_code == 200
            api_provider = providers[-1]
            assert len(api_provider.calls) == (2 if command == "retrieve" else 3)
            args = [
                command,
                "--data-dir",
                str(data),
                "--algorithm",
                "semantic",
                "--model-dir",
                str(model),
                "--k",
                "2",
            ]
            if command == "retrieve":
                args += ["--query", "backup"]
            assert cli.main(args, provider_factory=factory) == 0
            output = capsys.readouterr().out
            assert response.json() == json.loads(output)
            if command == "evaluate":
                assert response.text == output
                assert (
                    response.json()["embedding_provenance"]["provider_kind"]
                    == "test-fixture"
                )
    assert len(providers) == 4


def test_configured_health_and_bm25_do_no_model_work(resources, monkeypatch):
    data, model = resources

    def forbidden(*args, **kwargs):
        raise AssertionError("Health/BM25 reached model work")

    monkeypatch.setattr(model_preparation, "validate_prepared_model", forbidden)
    from rag_reliability_lab import sentence_transformer_adapter as adapter

    monkeypatch.setattr(adapter.metadata, "version", forbidden)
    with TestClient(
        api.create_app(
            data,
            semantic_configuration=configuration(model),
            provider_factory=forbidden,
        )
    ) as client:
        assert client.get("/health").json() == {"status": "ok"}
        for route, payload in (("/retrieve", {"query": "backup"}), ("/evaluate", {})):
            default = client.post(route, json=payload)
            explicit = client.post(route, json={**payload, "algorithm": "bm25"})
            assert default.status_code == explicit.status_code == 200
            assert default.text == explicit.text


@pytest.mark.parametrize("route", ["/retrieve", "/evaluate"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("algorithm", None),
        ("algorithm", True),
        ("algorithm", 1),
        ("algorithm", []),
        ("algorithm", {}),
        ("algorithm", "SEMANTIC"),
        ("model_dir", "/private/model"),
        ("cache_dir", "/private/cache"),
        ("model_id", "private-model"),
        ("revision", "private-revision"),
        ("download", True),
        ("cache", True),
        ("candidate_depth", 5),
        ("rank_constant", 1),
    ],
)
def test_strict_selection_and_forbidden_controls(
    tmp_path, monkeypatch, route, field, value
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid request reached fixtures")

    monkeypatch.setattr(api, "load_documents", forbidden)
    monkeypatch.setattr(api, "load_dataset", forbidden)
    payload = {field: value}
    if field != "algorithm":
        payload["algorithm"] = "hybrid"
    if route == "/retrieve":
        payload["query"] = "backup"
    with TestClient(api.create_app(tmp_path)) as client:
        response = client.post(route, json=payload)
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid request payload."}


@pytest.mark.parametrize("route", ["/retrieve", "/evaluate"])
@pytest.mark.parametrize(
    "failure", ["disabled", "missing-model", "corrupt-model", "missing-extra", "cache"]
)
@pytest.mark.parametrize("algorithm", ["semantic", "hybrid"])
def test_model_backed_unavailable_is_safe(
    resources, monkeypatch, route, failure, algorithm
):
    data, model = resources
    config = None if failure == "disabled" else configuration(model)
    factory = Provider
    if failure == "missing-model":
        config = configuration(model.parent / "private-missing-model")
    elif failure == "corrupt-model":
        (model / "model.safetensors").write_bytes(b"corrupt")
    elif failure == "missing-extra":
        from rag_reliability_lab import sentence_transformer_adapter as adapter

        def missing(name):
            raise adapter.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(adapter.metadata, "version", missing)
        factory = None
    elif failure == "cache":
        config = RetrievalConfiguration(
            algorithm="semantic", model_dir=model, cache_dir=model
        )
    with TestClient(
        api.create_app(
            data,
            semantic_configuration=config,
            provider_factory=factory,
        )
    ) as client:
        payload = {"algorithm": algorithm}
        if route == "/retrieve":
            payload["query"] = "backup"
        response = client.post(route, json=payload)
        assert response.status_code == 503
        assert response.json() == {
            "detail": f"{algorithm.capitalize()} retrieval is unavailable."
        }


@pytest.mark.parametrize(
    "route,target", [("/retrieve", "retrieve"), ("/evaluate", "evaluate")]
)
@pytest.mark.parametrize("algorithm", ["bm25", "semantic", "hybrid"])
def test_unexpected_failure_is_generic_500(
    resources, monkeypatch, route, target, algorithm, caplog
):
    def failed(*args, **kwargs):
        raise RuntimeError("/private/path secret traceback details")

    monkeypatch.setattr(api, target, failed)
    with TestClient(
        api.create_app(
            resources[0],
            semantic_configuration=configuration(resources[1]),
        )
    ) as client:
        payload = {"algorithm": algorithm}
        if target == "retrieve":
            payload["query"] = "backup"
        response = client.post(route, json=payload)
        assert response.status_code == 500
        assert response.json() == {"detail": "Internal server error."}
    assert f"Unexpected {target} failure (RuntimeError)" in caplog.text
    assert "/private/path" not in caplog.text
    assert "secret traceback details" not in caplog.text


@pytest.mark.parametrize("algorithm", ["semantic", "hybrid"])
def test_environment_is_captured_once_without_model_loading(
    resources, monkeypatch, algorithm
):
    data, model = resources
    providers = []

    def factory(path):
        assert path == model
        providers.append(path)
        return Provider(path)

    monkeypatch.setenv("RAG_LAB_MODEL_DIR", str(model))
    cache = model.parent / "cache"
    monkeypatch.setenv("RAG_LAB_CACHE_DIR", str(cache))
    application = api.create_app(data, provider_factory=factory)
    assert providers == [] and not cache.exists()
    monkeypatch.setenv("RAG_LAB_MODEL_DIR", str(model.parent / "missing"))
    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert providers == []
        assert (
            client.post("/evaluate", json={"algorithm": algorithm}).status_code == 200
        )
    assert providers == [model]
    assert list(cache.glob("*.json"))


def test_explicit_configuration_overrides_environment(resources, monkeypatch):
    data, model = resources
    monkeypatch.setenv("RAG_LAB_MODEL_DIR", "")
    monkeypatch.setenv("RAG_LAB_CACHE_DIR", "")
    with TestClient(
        api.create_app(
            data,
            semantic_configuration=configuration(model),
            provider_factory=Provider,
        )
    ) as client:
        assert (
            client.post("/evaluate", json={"algorithm": "semantic"}).status_code == 200
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"RAG_LAB_MODEL_DIR": ""},
        {"RAG_LAB_CACHE_DIR": "cache"},
        {"RAG_LAB_MODEL_DIR": "model", "RAG_LAB_CACHE_DIR": ""},
    ],
)
def test_invalid_environment_configuration_fails_at_construction(monkeypatch, settings):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        api.create_app()


def test_provider_inference_failure_returns_safe_503(resources):
    class FailedProvider(Provider):
        def encode(self, texts):
            if texts == ("route",):
                raise EmbeddingProviderError("Local inference failed.")
            return super().encode(texts)

    with TestClient(
        api.create_app(
            resources[0],
            semantic_configuration=configuration(resources[1]),
            provider_factory=FailedProvider,
        )
    ) as client:
        response = client.post("/evaluate", json={"algorithm": "semantic"})
        assert response.status_code == 503
        assert response.json() == {"detail": "Semantic retrieval is unavailable."}
