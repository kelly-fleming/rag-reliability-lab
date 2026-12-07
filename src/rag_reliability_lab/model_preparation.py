"""The explicit download workflow and offline integrity boundary for MiniLM."""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_reliability_lab.embeddings import EmbeddingProviderError, EmbeddingSettings

MANIFEST_NAME = "rag-lab-model.json"
MODEL_FILES = (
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
)


class ModelPreparationError(EmbeddingProviderError):
    """Safe preparation or integrity failure without paths or upstream details."""


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _no_links(path: Path) -> None:
    for candidate in (path, *path.absolute().parents):
        if candidate.is_symlink() or candidate.is_junction():
            raise ModelPreparationError("Model paths must not use symbolic links.")


def _manifest(directory: Path) -> dict:
    settings = EmbeddingSettings()
    hashes = {}
    for name in MODEL_FILES:
        path = directory / name
        _no_links(path)
        if not path.is_file() or path.stat().st_size == 0:
            raise ModelPreparationError("Required local model files are missing.")
        hashes[name] = _hash_file(path)
    return {
        "schema": 1,
        "model_id": settings.model_id,
        "revision": settings.revision,
        "files": hashes,
    }


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate manifest key")
        value[key] = item
    return value


def validate_prepared_model(directory: Path | str) -> dict:
    """Verify exact inventory and hashes using local files only, with no imports."""
    try:
        directory = Path(directory)
        _no_links(directory)
        manifest_path = directory / MANIFEST_NAME
        _no_links(manifest_path)
        recorded = json.loads(
            manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
        expected = _manifest(directory)
        if json.dumps(recorded, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ModelPreparationError(
                "Local model manifest or file integrity is invalid."
            )
        inventory = set()
        for path in directory.rglob("*"):
            _no_links(path)
            if path.is_file():
                inventory.add(path.relative_to(directory).as_posix())
        if inventory != {*MODEL_FILES, MANIFEST_NAME}:
            raise ModelPreparationError("Local model inventory is invalid.")
        return expected
    except ModelPreparationError:
        raise
    except (OSError, ValueError, TypeError, RuntimeError, RecursionError):
        raise ModelPreparationError(
            "Local model manifest or file integrity is invalid."
        ) from None


def _check_destination(
    destination: Path, cache_dir: Path | str | None, fixture_dirs: Sequence[Path | str]
) -> None:
    _no_links(destination)
    resolved = destination.resolve()
    protected = (
        Path("data"),
        Path(__file__).absolute().parents[2] / "data",
        Path(".rag-cache"),
        *(Path(path) for path in fixture_dirs),
    )
    if cache_dir is not None:
        protected = (*protected, Path(cache_dir))
    for path in protected:
        other = path.resolve()
        if resolved.is_relative_to(other) or other.is_relative_to(resolved):
            raise ModelPreparationError(
                "Model destination overlaps fixtures or cache storage."
            )


def _download_file(**kwargs) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ModelPreparationError(
            "Model preparation requires the semantic extra."
        ) from None
    return hf_hub_download(**kwargs)


def prepare_model(
    model_dir: Path | str,
    *,
    downloader: Callable[..., str] | None = None,
    cache_dir: Path | str | None = None,
    fixture_dirs: Sequence[Path | str] = (),
) -> dict:
    """Prepare an explicit destination; existing conflicting contents are never removed.

    The downloader seam is for deterministic test fixtures. Only this operation
    downloads model files; normal provider construction/inference stays offline.
    """
    try:
        if not isinstance(model_dir, (str, Path)) or not str(model_dir).strip():
            raise ModelPreparationError("An explicit model destination is required.")
        destination = Path(model_dir).absolute()
        _check_destination(destination, cache_dir, fixture_dirs)
        if destination.exists():
            return validate_prepared_model(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        settings = EmbeddingSettings()
        download = downloader if downloader is not None else _download_file
        with tempfile.TemporaryDirectory(
            prefix=".rag-model-", dir=destination.parent
        ) as temporary:
            stage = Path(temporary)
            downloads = stage / "downloads"
            payload = stage / "model"
            payload.mkdir()
            for name in MODEL_FILES:
                downloaded = Path(
                    download(
                        repo_id=settings.model_id,
                        revision=settings.revision,
                        filename=name,
                        local_dir=str(downloads),
                        token=False,
                    )
                )
                # Only explicitly selected files enter the published model.
                _no_links(downloaded)
                if not downloaded.resolve().is_relative_to(downloads.resolve()):
                    raise ModelPreparationError(
                        "Downloaded model file location is invalid."
                    )
                target = payload / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(downloaded, target)
            manifest = _manifest(payload)
            (payload / MANIFEST_NAME).write_text(
                json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )
            validate_prepared_model(payload)
            _check_destination(destination, cache_dir, fixture_dirs)
            if destination.exists():
                raise ModelPreparationError("Model destination already exists.")
            payload.rename(destination)
        return manifest
    except ModelPreparationError:
        raise
    except Exception:
        raise ModelPreparationError(
            "Unable to prepare the fixed local model."
        ) from None
