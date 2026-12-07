"""CLI selection, offline fixture providers, and protected report destinations."""

import json
import os
from pathlib import Path

import pytest

from rag_reliability_lab import cli, runtime
from rag_reliability_lab.embeddings import (
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
)
from rag_reliability_lab.model_preparation import prepare_model
from rag_reliability_lab.vector_cache import VectorCacheError


@pytest.fixture
def resources(tmp_path):
    data = tmp_path / "fixtures"
    data.mkdir()
    (data / "documents.json").write_text(
        json.dumps(
            [
                {"id": "doc-001", "title": "Backup", "body": "retention", "tags": []},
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
    prepare_model(model, downloader=download)
    return data, model, tmp_path / "cache"


class Provider:
    provenance = EmbeddingProvenance(
        EmbeddingSettings(),
        "test-fixture",
        "cli-fixture-v1",
        (("fixture", "1"),),
    )

    def __init__(self, path):
        self.calls = []
        print("model progress")

    def encode(self, texts):
        self.calls.append(tuple(texts))
        print("encoding progress")
        return [[1.0] + [0.0] * 383 for _ in texts]


def arguments(resources, command="evaluate", *extra):
    data, model, cache = resources
    args = [
        command,
        "--data-dir",
        str(data),
        "--algorithm",
        "semantic",
        "--model-dir",
        str(model),
        "--cache-dir",
        str(cache),
        *extra,
    ]
    if command == "retrieve":
        args.extend(["--query", "backup"])
    return args


@pytest.mark.parametrize("command", ["retrieve", "evaluate"])
def test_semantic_json_and_progress_streams(resources, capsys, command):
    providers = []

    def factory(path):
        assert path == resources[1]
        provider = Provider(path)
        providers.append(provider)
        return provider

    args = arguments(resources, command)
    assert cli.main(args, provider_factory=factory) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert "model progress" in captured.err
    assert "encoding progress" in captured.err
    if command == "retrieve":
        assert result == [
            {"document_id": "doc-001", "title": "Backup", "rank": 1, "score": 1.0}
        ]
    else:
        assert result["schema_version"] == "2"
        assert result["embedding_provenance"]["provider_kind"] == "test-fixture"
    assert len(providers[0].calls) == 2
    assert cli.main(args, provider_factory=factory) == 0
    assert capsys.readouterr().out == captured.out
    assert len(providers[1].calls) == 1  # Warm cache encodes only the query.


@pytest.mark.parametrize("command", ["retrieve", "evaluate"])
@pytest.mark.parametrize(
    "options",
    [
        ["--algorithm", "semantic"],
        ["--model-dir", "model"],
        ["--cache-dir", "cache"],
        ["--algorithm", "unknown"],
    ],
)
def test_invalid_selection_precedes_fixture_work(monkeypatch, capsys, command, options):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid selection reached fixtures")

    monkeypatch.setattr(cli, "load_documents", forbidden)
    monkeypatch.setattr(cli, "load_dataset", forbidden)
    args = [command, *options]
    if command == "retrieve":
        args += ["--query", "backup"]
    assert cli.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err


@pytest.mark.parametrize("command", ["retrieve", "evaluate"])
def test_explicit_bm25_uses_shared_factory(resources, monkeypatch, capsys, command):
    original = runtime.BM25Retriever
    builds = []

    def factory(corpus):
        builds.append(tuple(corpus))
        return original(builds[-1])

    monkeypatch.setattr(runtime, "BM25Retriever", factory)
    args = [command, "--data-dir", str(resources[0]), "--algorithm", "bm25"]
    if command == "retrieve":
        args += ["--query", "backup"]
    assert cli.main(args) == 0
    assert len(builds) == 1
    assert json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("command", ["retrieve", "evaluate"])
@pytest.mark.parametrize("failure", ["extra", "model", "missing-model", "cache"])
def test_resource_failures_are_safe(resources, monkeypatch, capsys, command, failure):
    def missing_extra(path):
        raise EmbeddingProviderError("Semantic dependencies are unavailable.")

    factory = missing_extra if failure == "extra" else Provider
    if failure == "model":
        (resources[1] / "model.safetensors").unlink()
    elif failure == "cache":

        def fail_write(*args):
            raise VectorCacheError("Unable to write document vector cache.")

        from rag_reliability_lab.vector_cache import DocumentVectorCache

        monkeypatch.setattr(DocumentVectorCache, "_write", fail_write)
    args = arguments(resources, command)
    if failure == "missing-model":
        args[args.index("--model-dir") + 1] = str(resources[1].parent / "absent-model")
    assert cli.main(args, provider_factory=factory) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err
    assert str(resources[1]) not in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "kind", ["manifest", "weight", "cache", "new-model-file", "hardlink"]
)
def test_overwrite_cannot_replace_resources(resources, capsys, kind):
    args = arguments(resources)
    assert cli.main(args, provider_factory=Provider) == 0
    capsys.readouterr()
    model, cache = resources[1:]
    if kind == "cache":
        output = next(cache.glob("*.json"))
    elif kind == "manifest":
        from rag_reliability_lab.model_preparation import MANIFEST_NAME

        output = model / MANIFEST_NAME
    elif kind == "new-model-file":
        output = model / "report.json"
    elif kind == "hardlink":
        output = model.parent / "alias.json"
        os.link(model / "model.safetensors", output)
    else:
        output = model / "model.safetensors"
    before = output.read_bytes() if output.exists() else None
    assert (
        cli.main(
            [*args, "--output", str(output), "--overwrite"], provider_factory=Provider
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "must not replace model or cache resources" in captured.err
    assert (output.read_bytes() if output.exists() else None) == before


def test_semantic_report_file_requires_overwrite(resources, capsys):
    output = resources[0].parent / "report.json"
    args = arguments(resources, "evaluate", "--output", str(output))
    assert cli.main(args, provider_factory=Provider) == 0
    assert capsys.readouterr().out == ""
    before = output.read_bytes()
    assert json.loads(before)["algorithm"] == "semantic"
    assert cli.main(args, provider_factory=Provider) == 1
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == before
    assert cli.main([*args, "--overwrite"], provider_factory=Provider) == 0
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == before


def test_cache_is_opt_in_and_fixtures_remain_protected(resources, capsys):
    args = arguments(resources)
    cache_option = args.index("--cache-dir")
    del args[cache_option : cache_option + 2]
    output = resources[0] / "documents.json"
    before = output.read_bytes()
    assert cli.main(args, provider_factory=Provider) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == "2"
    assert not resources[2].exists()
    assert (
        cli.main(
            [*args, "--output", str(output), "--overwrite"],
            provider_factory=Provider,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "must not replace dataset fixtures" in captured.err
    assert output.read_bytes() == before


def test_default_adapter_missing_extra_is_safe(resources, monkeypatch, capsys):
    from rag_reliability_lab import sentence_transformer_adapter as adapter

    def unavailable(name):
        raise adapter.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(adapter.metadata, "version", unavailable)
    assert cli.main(arguments(resources)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "install the semantic extra" in captured.err
    assert str(resources[1]) not in captured.err
