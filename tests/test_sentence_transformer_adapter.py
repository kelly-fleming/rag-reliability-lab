"""Stubbed optional libraries exercise the CPU adapter without ML packages."""

import sys
from types import SimpleNamespace

import pytest

from rag_reliability_lab.embeddings import EmbeddingProviderError
from rag_reliability_lab.models import Document
from rag_reliability_lab.semantic import SemanticRetriever
from rag_reliability_lab.sentence_transformer_adapter import (
    RUNTIME_PACKAGES,
    SentenceTransformerProvider,
)


@pytest.fixture
def libraries(monkeypatch):
    from rag_reliability_lab import sentence_transformer_adapter as adapter

    calls = []

    class StubModel:
        def __init__(self, path, **kwargs):
            calls.append(("load", path, kwargs))
            self.prompts = {"unexpected": "prefix"}
            self.default_prompt_name = "unexpected"

        def to(self, **kwargs):
            calls.append(("to", kwargs))
            return self

        def eval(self):
            calls.append(("eval",))
            return self

        def get_embedding_dimension(self):
            return 384

        def encode(self, texts, **kwargs):
            assert self.max_seq_length == 256
            assert self.prompts == {} and self.default_prompt_name is None
            calls.append(("encode", texts, kwargs))
            print("library noise")
            rows = [[float(i + 1)] + [0.0] * 383 for i in range(len(texts))]
            return SimpleNamespace(tolist=lambda: rows)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="torch-float32"))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=StubModel),
    )
    monkeypatch.setattr(adapter.metadata, "version", lambda name: "test-version")
    # Isolate library argument tests from the separately exercised integrity I/O.
    monkeypatch.setattr(adapter, "validate_prepared_model", lambda directory: {})
    return calls, StubModel


def test_lazy_load_fixed_arguments_order_and_reuse(tmp_path, libraries, capsys):
    calls, model = libraries
    provider = SentenceTransformerProvider(tmp_path)
    assert calls == []
    assert dict(provider.provenance.runtime_versions) == {
        name: "test-version" for name in RUNTIME_PACKAGES
    }
    assert calls == []
    texts = [f"text-{i}" for i in range(17)]
    rows = provider.encode(texts)
    assert [row[0] for row in rows] == list(range(1, 18))
    assert texts == [f"text-{i}" for i in range(17)]
    load = calls[0]
    assert load[1] == str(tmp_path.resolve())
    assert load[2] == {
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "device": "cpu",
        "backend": "torch",
        "local_files_only": True,
        "trust_remote_code": False,
        "token": False,
        "model_kwargs": {"use_safetensors": True},
        "processor_kwargs": {"local_files_only": True, "trust_remote_code": False},
        "config_kwargs": {"local_files_only": True, "trust_remote_code": False},
        "prompts": {},
        "default_prompt_name": None,
    }
    assert calls[1] == ("to", {"device": "cpu", "dtype": "torch-float32"})
    assert calls[2] == ("eval",)
    assert calls[3] == (
        "encode",
        texts,
        {
            "batch_size": 8,
            "show_progress_bar": False,
            "precision": "float32",
            "convert_to_numpy": True,
            "convert_to_tensor": False,
            "normalize_embeddings": True,
            "device": "cpu",
            "prompt": "",
            "prompt_name": None,
        },
    )
    provider.encode(["second query"])
    assert len([call for call in calls if call[0] == "load"]) == 1
    # Library output stays on the caller's streams; the CLI owns JSON isolation.
    assert capsys.readouterr().out == "library noise\nlibrary noise\n"


def test_concurrent_providers_preserve_process_streams(
    tmp_path, libraries, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    _, model = libraries
    streams = sys.stdout, sys.stderr
    gate = Barrier(3)
    original = model.encode

    def overlapping_encode(self, *args, **kwargs):
        gate.wait(timeout=5)
        try:
            assert (sys.stdout, sys.stderr) == streams
            return original(self, *args, **kwargs)
        finally:
            gate.wait(timeout=5)

    monkeypatch.setattr(model, "encode", overlapping_encode)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(SentenceTransformerProvider(tmp_path).encode, ["q"])
            for _ in range(2)
        ]
        gate.wait(timeout=5)
        try:
            assert (sys.stdout, sys.stderr) == streams
        finally:
            gate.wait(timeout=5)
        assert all(future.result()[0][0] == 1.0 for future in futures)
    assert (sys.stdout, sys.stderr) == streams


def test_existing_semantic_provider_injection_path(tmp_path, libraries):
    calls, model = libraries
    index = SemanticRetriever(
        [Document("id", "Title", "Body", ())],
        provider=SentenceTransformerProvider(tmp_path),
    )
    assert index.retrieve("query")[0]["score"] == 1.0
    assert [call[1] for call in calls if call[0] == "encode"] == [
        ["Title\n\nBody"],
        ["query"],
    ]
    assert index.provenance.provider_kind == "sentence-transformers"


def test_missing_directory_does_not_load(tmp_path, libraries):
    calls, model = libraries
    with pytest.raises(
        EmbeddingProviderError, match="Local model files are unavailable"
    ):
        SentenceTransformerProvider(tmp_path / "missing").encode(["q"])
    assert calls == []


def test_missing_distribution_is_safe(tmp_path, libraries, monkeypatch):
    from rag_reliability_lab import sentence_transformer_adapter as adapter

    def missing(name):
        raise adapter.metadata.PackageNotFoundError("private path")

    monkeypatch.setattr(adapter.metadata, "version", missing)
    with pytest.raises(EmbeddingProviderError, match="install the semantic extra"):
        SentenceTransformerProvider(tmp_path).encode(["q"])


def test_missing_import_is_safe(tmp_path, libraries, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingProviderError, match="install the semantic extra"):
        SentenceTransformerProvider(tmp_path).encode(["q"])


def test_model_load_failure_and_retry(tmp_path, libraries, monkeypatch):
    calls, model = libraries

    def fail(*args, **kwargs):
        raise RuntimeError("private model path")

    module = sys.modules["sentence_transformers"]
    monkeypatch.setattr(module, "SentenceTransformer", fail)
    provider = SentenceTransformerProvider(tmp_path)
    with pytest.raises(EmbeddingProviderError, match="Unable to load the fixed local"):
        provider.encode(["q"])
    monkeypatch.setattr(module, "SentenceTransformer", model)
    assert provider.encode(["q"])[0][0] == 1.0


@pytest.mark.parametrize(
    "invalid",
    [None, [], [[0] * 384], [[True] + [0] * 383], [[float("nan")] + [0] * 383]],
)
def test_output_validation(tmp_path, libraries, monkeypatch, invalid):
    calls, model = libraries
    monkeypatch.setattr(
        model, "encode", lambda *a, **k: SimpleNamespace(tolist=lambda: invalid)
    )
    with pytest.raises(
        EmbeddingProviderError, match="inference failed or returned invalid vectors"
    ):
        SentenceTransformerProvider(tmp_path).encode(["q"])


def test_inference_failure_is_safe(tmp_path, libraries, monkeypatch):
    calls, model = libraries

    def fail(*args, **kwargs):
        raise RuntimeError("private query and path")

    monkeypatch.setattr(model, "encode", fail)
    with pytest.raises(
        EmbeddingProviderError,
        match="^Embedding inference failed or returned invalid vectors.$",
    ):
        SentenceTransformerProvider(tmp_path).encode(["q"])


def test_invalid_input_and_empty_batch_do_not_load(tmp_path, libraries):
    calls, model = libraries
    provider = SentenceTransformerProvider(tmp_path)
    for invalid in (None, "q", [False], [1]):
        with pytest.raises(EmbeddingProviderError, match="ordered sequence of strings"):
            provider.encode(invalid)
    assert provider.encode([]) == ()
    assert calls == []


def test_incompatible_model_dimensions_fail_without_encoding(
    tmp_path, libraries, monkeypatch
):
    calls, model = libraries
    monkeypatch.setattr(model, "get_embedding_dimension", lambda self: 768)
    with pytest.raises(EmbeddingProviderError, match="Unable to load the fixed local"):
        SentenceTransformerProvider(tmp_path).encode(["q"])
    assert not any(call[0] == "encode" for call in calls)


def test_integrity_checked_before_model_import_or_load(
    tmp_path, libraries, monkeypatch
):
    from rag_reliability_lab import sentence_transformer_adapter as adapter
    from rag_reliability_lab.model_preparation import validate_prepared_model

    calls, model = libraries
    monkeypatch.setattr(adapter, "validate_prepared_model", validate_prepared_model)
    with pytest.raises(
        EmbeddingProviderError, match="manifest or file integrity is invalid"
    ):
        SentenceTransformerProvider(tmp_path).encode(["q"])
    assert calls == []


def test_prepared_directory_integrity_on_adapter_path(tmp_path, libraries, monkeypatch):
    from rag_reliability_lab import sentence_transformer_adapter as adapter
    from rag_reliability_lab.model_preparation import (
        MODEL_FILES,
        prepare_model,
        validate_prepared_model,
    )

    def fake_download(**kwargs):
        from pathlib import Path

        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
        return str(path)

    directory = tmp_path / "model"
    prepare_model(directory, downloader=fake_download)
    monkeypatch.setattr(adapter, "validate_prepared_model", validate_prepared_model)
    assert SentenceTransformerProvider(directory).encode(["q"])[0][0] == 1.0
    (directory / MODEL_FILES[0]).write_bytes(b"changed")
    with pytest.raises(
        EmbeddingProviderError, match="manifest or file integrity is invalid"
    ):
        SentenceTransformerProvider(directory).encode(["q"])
