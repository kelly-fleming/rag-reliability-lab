"""Explicit opt-in JSON caching of document vectors, never query vectors."""

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

from rag_reliability_lab.embeddings import (
    EmbeddingError,
    EmbeddingProvenance,
    document_embedding_text,
    validate_vectors,
)
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import RetrievalError

CACHE_SCHEMA = 1


class VectorCacheError(RetrievalError):
    """Safe cache input or I/O failure without host paths."""


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def provenance_metadata(provenance: EmbeddingProvenance) -> dict:
    """Serialize the validated captured provenance used for identity and reports."""
    if not isinstance(provenance, EmbeddingProvenance):
        raise VectorCacheError("Invalid cache embedding provenance.")
    try:
        validated = replace(provenance, settings=replace(provenance.settings))
    except EmbeddingError:
        raise VectorCacheError("Invalid cache embedding provenance.") from None
    metadata = asdict(validated)
    metadata["runtime_versions"] = sorted(validated.runtime_versions)
    return metadata


def document_cache_identity(
    documents: Sequence[Document], provenance: EmbeddingProvenance
) -> dict:
    """Fingerprint ordered IDs and exact recipe text; tags do not affect identity."""
    inputs = []
    seen = set()
    for document in documents:
        if (
            not isinstance(document, Document)
            or not isinstance(document.id, str)
            or not document.id.strip()
            or document.id in seen
        ):
            raise VectorCacheError("Cache requires unique nonempty document IDs.")
        seen.add(document.id)
        try:
            text = document_embedding_text(document)
        except EmbeddingError:
            raise VectorCacheError("Cache requires document text fields.") from None
        inputs.append((document.id, text))
    if not inputs:
        raise VectorCacheError("Cache requires at least one document.")
    return {
        "schema": CACHE_SCHEMA,
        "corpus_fingerprint": _digest(inputs),
        "document_ids": [document.id for document in documents],
        "provenance": provenance_metadata(provenance),
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


class DocumentVectorCache:
    """Use only when explicitly supplied to a document preparation operation.

    Construction does no I/O. Cache entries contain identity metadata and document
    vectors only; exact document texts are hashed rather than stored. Invalid
    readable entries are misses. Permission and write failures are safe errors.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        model_dir: Path | str | None = None,
        fixture_dirs: Sequence[Path | str] = (),
    ) -> None:
        self.directory = Path(directory)
        self._model_dir = Path(model_dir) if model_dir is not None else None
        self._fixture_dirs = (
            Path("data"),
            Path(__file__).absolute().parents[2] / "data",
            *(Path(path) for path in fixture_dirs),
        )

    def validate_location(self) -> None:
        """Check configured location before expensive provider construction."""
        self._check_location(self.directory / "location-check.json")

    def _check_location(self, destination: Path) -> None:
        try:
            # Reject linked ancestors too, including Windows directory junctions.
            for path in (destination, *destination.absolute().parents):
                if path.is_symlink() or path.is_junction():
                    raise VectorCacheError(
                        "Cache location must not use symbolic links."
                    )
            directory = self.directory.resolve()
            protected = self._fixture_dirs
            if self._model_dir is not None:
                protected = (*protected, self._model_dir)
            for path in protected:
                resolved = path.resolve()
                if directory.is_relative_to(resolved) or resolved.is_relative_to(
                    directory
                ):
                    raise VectorCacheError(
                        "Cache location overlaps a protected fixture or model directory."
                    )
        except VectorCacheError:
            raise
        except (OSError, RuntimeError, ValueError):
            raise VectorCacheError(
                "Unable to use document vector cache location."
            ) from None

    def _write(self, destination: Path, entry: dict) -> None:
        temporary = None
        try:
            self._check_location(destination)
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=destination.stem + ".",
                suffix=".tmp",
                dir=self.directory,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(_canonical(entry) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._check_location(destination)
            os.replace(temporary, destination)
        except OSError:
            raise VectorCacheError("Unable to write document vector cache.") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    raise VectorCacheError(
                        "Unable to clean document vector cache temporary file."
                    ) from None

    def load_or_encode(
        self,
        documents: Sequence[Document],
        provenance: EmbeddingProvenance,
        encode: Callable[[], Sequence[Sequence[float]]],
    ) -> tuple[tuple[float, ...], ...]:
        identity = document_cache_identity(documents, provenance)
        fingerprint = _digest(identity)
        destination = self.directory / (fingerprint + ".json")
        self._check_location(destination)
        dimensions = provenance.settings.dimensions
        try:
            raw = destination.read_text(encoding="utf-8")
        except FileNotFoundError:
            raw = None
        except UnicodeError:
            raw = None
        except OSError:
            raise VectorCacheError("Unable to read document vector cache.") from None
        if raw is not None:
            try:
                entry = json.loads(raw, object_pairs_hook=_unique_object)
                if (
                    not isinstance(entry, dict)
                    or set(entry) != {"identity", "fingerprint", "vectors"}
                    or entry["fingerprint"] != fingerprint
                    or _canonical(entry["identity"]) != _canonical(identity)
                ):
                    raise ValueError("Cache identity mismatch")
                return validate_vectors(
                    entry["vectors"], count=len(documents), dimensions=dimensions
                )
            except (ValueError, TypeError, RecursionError):
                pass
        vectors = validate_vectors(
            encode(), count=len(documents), dimensions=dimensions
        )
        entry = {"identity": identity, "fingerprint": fingerprint, "vectors": vectors}
        self._write(destination, entry)
        return vectors
