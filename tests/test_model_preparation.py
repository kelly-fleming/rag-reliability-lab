"""Pinned preparation workflow with fake downloads; no model weights or network."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from rag_reliability_lab import cli
from rag_reliability_lab.embeddings import EmbeddingSettings
from rag_reliability_lab.model_preparation import (
    MANIFEST_NAME,
    MODEL_FILES,
    ModelPreparationError,
    prepare_model,
    validate_prepared_model,
)


class DownloadFixture:
    """Write tiny test fixture bytes instead of real model files."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("fixture: " + kwargs["filename"]).encode("utf-8"))
        # Simulate library metadata that must not reach the published directory.
        metadata = Path(kwargs["local_dir"]) / ".cache"
        metadata.mkdir(exist_ok=True)
        (metadata / "download.lock").write_text("fixture", encoding="utf-8")
        print("download progress")
        return str(path)


def test_pinned_selection_manifest_repeat_and_clean_publication(tmp_path, capsys):
    destination = tmp_path / "model"
    download = DownloadFixture()
    manifest = prepare_model(destination, downloader=download)
    settings = EmbeddingSettings()
    assert [call["filename"] for call in download.calls] == list(MODEL_FILES)
    for call in download.calls:
        assert call == {
            "repo_id": settings.model_id,
            "revision": settings.revision,
            "filename": call["filename"],
            "local_dir": call["local_dir"],
            "token": False,
        }
        assert Path(call["local_dir"]).parent.parent == destination.parent
    assert "model.safetensors" in MODEL_FILES
    assert set(MODEL_FILES) == {
        "1_Pooling/config.json",
        "config.json",
        "config_sentence_transformers.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    }
    assert not any(
        name.endswith((".bin", ".onnx", ".h5", ".py")) for name in MODEL_FILES
    )
    assert set(manifest) == {"schema", "model_id", "revision", "files"}
    assert (
        manifest["files"]["model.safetensors"]
        == hashlib.sha256(b"fixture: model.safetensors").hexdigest()
    )
    assert validate_prepared_model(destination) == manifest
    before = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    assert prepare_model(destination, downloader=download) == manifest
    assert len(download.calls) == len(MODEL_FILES)
    assert set(tmp_path.iterdir()) == {destination}
    assert {path.as_posix() for path in before} == {*MODEL_FILES, MANIFEST_NAME}
    assert capsys.readouterr().out == "download progress\n" * len(MODEL_FILES)
    other = tmp_path / "second-model"
    prepare_model(other, downloader=DownloadFixture())
    assert (other / MANIFEST_NAME).read_bytes() == (
        destination / MANIFEST_NAME
    ).read_bytes()


@pytest.mark.parametrize("failure", ["exception", "missing", "empty", "interrupt"])
def test_partial_download_does_not_publish_and_cleans_staging(tmp_path, failure):
    destination = tmp_path / "model"
    fixture = DownloadFixture()

    def download(**kwargs):
        if kwargs["filename"] == MODEL_FILES[2]:
            if failure == "exception":
                raise RuntimeError("private path or token")
            if failure == "interrupt":
                raise KeyboardInterrupt()
            path = Path(kwargs["local_dir"]) / kwargs["filename"]
            if failure == "empty":
                path.write_bytes(b"")
            return str(path)
        return fixture(**kwargs)

    expected = KeyboardInterrupt if failure == "interrupt" else ModelPreparationError
    with pytest.raises(expected):
        prepare_model(destination, downloader=download)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "damage",
    [
        "revision",
        "model",
        "schema",
        "hash",
        "missing",
        "extra",
        "truncated",
        "changed-file",
    ],
)
def test_conflicting_prepared_directory_is_preserved(tmp_path, damage):
    destination = tmp_path / "model"
    prepare_model(destination, downloader=DownloadFixture())
    manifest_path = destination / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if damage == "changed-file":
        (destination / MODEL_FILES[0]).write_text("changed", encoding="utf-8")
    elif damage == "extra":
        (destination / "custom.py").write_text("raise RuntimeError()", encoding="utf-8")
    elif damage == "missing":
        (destination / MODEL_FILES[0]).unlink()
    elif damage == "truncated":
        manifest_path.write_text("{", encoding="utf-8")
    else:
        if damage == "revision":
            manifest["revision"] = "main"
        elif damage == "model":
            manifest["model_id"] = "other"
        elif damage == "schema":
            manifest["schema"] = True
        else:
            manifest["files"][MODEL_FILES[0]] = "wrong"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    downloader = DownloadFixture()
    with pytest.raises(ModelPreparationError):
        prepare_model(destination, downloader=downloader)
    assert downloader.calls == []
    assert {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.parametrize("existing", ["file", "directory"])
def test_existing_unprepared_destination_refused(tmp_path, existing):
    destination = tmp_path / "model"
    if existing == "file":
        destination.write_text("keep", encoding="utf-8")
    else:
        destination.mkdir()
    with pytest.raises(ModelPreparationError):
        prepare_model(destination, downloader=DownloadFixture())
    assert destination.exists()


def test_missing_dependency_is_safe_and_cleans_staging(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ModelPreparationError, match="requires the semantic extra"):
        prepare_model(tmp_path / "model")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", ["cache", "fixture"])
@pytest.mark.parametrize("relation", ["same", "child", "parent"])
def test_protected_path_overlap_refused(tmp_path, kind, relation):
    protected = tmp_path / "protected"
    destination = {"same": protected, "child": protected / "model", "parent": tmp_path}[
        relation
    ]
    options = (
        {"cache_dir": protected} if kind == "cache" else {"fixture_dirs": (protected,)}
    )
    downloader = DownloadFixture()
    with pytest.raises(ModelPreparationError, match="overlaps fixtures or cache"):
        prepare_model(destination, downloader=downloader, **options)
    assert downloader.calls == []
    assert not protected.exists()


def test_linked_destination_rejected(tmp_path, monkeypatch):
    destination = tmp_path / "linked"
    original = Path.is_symlink
    monkeypatch.setattr(
        Path, "is_symlink", lambda path: path == destination or original(path)
    )
    with pytest.raises(ModelPreparationError, match="must not use symbolic links"):
        prepare_model(destination, downloader=DownloadFixture())


def test_downloader_returning_unrelated_file_is_refused(tmp_path):
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("keep", encoding="utf-8")
    with pytest.raises(ModelPreparationError, match="file location is invalid"):
        prepare_model(tmp_path / "model", downloader=lambda **kwargs: str(unrelated))
    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert set(tmp_path.iterdir()) == {unrelated}


def test_cli_preparation_output_and_repeat(tmp_path, monkeypatch, capsys):
    downloader = DownloadFixture()
    monkeypatch.setattr(
        cli,
        "prepare_model",
        lambda directory: prepare_model(directory, downloader=downloader),
    )
    args = ["prepare-model", "--model-dir", str(tmp_path / "model")]
    assert cli.main(args) == 0
    first = capsys.readouterr()
    assert first.err == "download progress\n" * len(MODEL_FILES)
    assert set(json.loads(first.out)) == {"schema", "model_id", "revision", "files"}
    assert str(tmp_path) not in first.out
    assert cli.main(args) == 0
    assert capsys.readouterr().out == first.out


def test_python_preparation_preserves_process_streams(tmp_path):
    streams = sys.stdout, sys.stderr
    download = DownloadFixture()

    def checked_download(**kwargs):
        assert (sys.stdout, sys.stderr) == streams
        return download(**kwargs)

    prepare_model(tmp_path / "model", downloader=checked_download)
    assert (sys.stdout, sys.stderr) == streams


def test_cli_missing_destination_is_usage_error(capsys):
    assert cli.main(["prepare-model"]) == 2
    assert capsys.readouterr().out == ""


def test_cli_safe_operation_error(monkeypatch, capsys):
    def fail(directory):
        raise ModelPreparationError("Unable to prepare the fixed local model.")

    monkeypatch.setattr(cli, "prepare_model", fail)
    assert cli.main(["prepare-model", "--model-dir", "model"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "rag-lab: Unable to prepare the fixed local model.\n"


def test_publish_failure_cleans_staging_without_success(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise PermissionError("private filesystem details")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(
        ModelPreparationError, match="^Unable to prepare the fixed local model.$"
    ):
        prepare_model(tmp_path / "model", downloader=DownloadFixture())
    assert list(tmp_path.iterdir()) == []


def test_destination_created_during_download_is_preserved(tmp_path):
    destination = tmp_path / "model"
    fixture = DownloadFixture()

    def download(**kwargs):
        result = fixture(**kwargs)
        if kwargs["filename"] == MODEL_FILES[-1]:
            destination.mkdir()
            (destination / "keep").write_text("unchanged", encoding="utf-8")
        return result

    with pytest.raises(ModelPreparationError, match="destination already exists"):
        prepare_model(destination, downloader=download)
    assert set(tmp_path.iterdir()) == {destination}
    assert (destination / "keep").read_text(encoding="utf-8") == "unchanged"
