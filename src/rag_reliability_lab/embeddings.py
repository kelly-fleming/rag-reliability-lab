"""Embedding contracts with no optional imports or operational work on import."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Protocol

from rag_reliability_lab.models import Document

TEXT_RECIPE_VERSION = "title-body-v1"


class EmbeddingError(ValueError):
    """Safe domain failure, excluding provider exception text and host paths."""


class EmbeddingConfigurationError(EmbeddingError):
    """Unsupported settings or invalid provenance."""


class EmbeddingProviderError(EmbeddingError):
    """Unavailable resources, inference failure, or invalid vectors."""


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    """The sole real-model configuration supported in this release."""

    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    backend: str = "cpu"
    dtype: str = "float32"
    batch_size: int = 8
    dimensions: int = 384
    max_sequence_length: int = 256
    normalize: bool = True
    prompt: str | None = None
    trust_remote_code: bool = False
    text_recipe_version: str = TEXT_RECIPE_VERSION

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not type(field.default) or value != field.default:
                raise EmbeddingConfigurationError("Unsupported embedding settings.")


@dataclass(frozen=True, slots=True)
class EmbeddingProvenance:
    """Actual identity; fake providers must use the test-fixture provider kind.

    Runtime versions are immutable owned (package, version) pairs, without paths.
    Fixed settings also describe the shape expected from injectable test fixtures.
    """

    settings: EmbeddingSettings
    provider_kind: str
    adapter_version: str
    runtime_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.settings, EmbeddingSettings):
            raise EmbeddingConfigurationError("Invalid embedding provenance.")
        if self.provider_kind not in ("sentence-transformers", "test-fixture"):
            raise EmbeddingConfigurationError("Unsupported embedding provider.")
        try:
            supplied_versions = tuple(self.runtime_versions)
        except TypeError:
            raise EmbeddingConfigurationError("Invalid runtime versions.") from None
        if any(
            not isinstance(pair, Sequence) or isinstance(pair, (str, bytes))
            for pair in supplied_versions
        ):
            raise EmbeddingConfigurationError("Invalid runtime versions.")
        versions = tuple(tuple(pair) for pair in supplied_versions)
        values = [self.adapter_version]
        names = set()
        for pair in versions:
            if len(pair) != 2 or not isinstance(pair[0], str) or pair[0] in names:
                raise EmbeddingConfigurationError("Invalid runtime versions.")
            names.add(pair[0])
            values.extend(pair)
        if any(
            not isinstance(value, str)
            or not value.strip()
            or any(char in value for char in ("/", "\\", "\n", "\r", ":"))
            for value in values
        ):
            raise EmbeddingConfigurationError("Invalid embedding version identifiers.")
        object.__setattr__(self, "runtime_versions", versions)


class EmbeddingProvider(Protocol):
    """Encode ordered strings to one normalized vector per string, in order.

    Coordinates must be finite numeric values excluding booleans, with nonzero
    norms and the provenance dimensions. Operational failures must be translated
    to safe EmbeddingProviderError messages. Encoding is always explicit.
    """

    @property
    def provenance(self) -> EmbeddingProvenance: ...

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def document_embedding_text(document: Document) -> str:
    """Apply title-body-v1 exactly, excluding tags and IDs."""
    if not isinstance(document, Document) or not all(
        isinstance(value, str) for value in (document.title, document.body)
    ):
        raise EmbeddingError("Embedding text requires a document with text fields.")
    return document.title + "\n\n" + document.body


def validate_vectors(
    vectors: Sequence[Sequence[float]], *, count: int, dimensions: int
) -> tuple[tuple[float, ...], ...]:
    """Own ordered output; reject the entire operation on malformed vectors.

    Normalization is a separate scoring operation. This boundary checks finite
    coordinates and nonzero norms without overflowing a sum of squared values.
    """
    if (
        type(count) is not int
        or count < 0
        or type(dimensions) is not int
        or dimensions < 1
    ):
        raise EmbeddingConfigurationError("Invalid vector shape requirements.")
    message = "Embedding provider returned invalid vectors."
    if not isinstance(vectors, Sequence) or isinstance(vectors, (str, bytes)):
        raise EmbeddingProviderError(message)
    if len(vectors) != count:
        raise EmbeddingProviderError(message)
    owned = []
    for vector in vectors:
        if (
            not isinstance(vector, Sequence)
            or isinstance(vector, (str, bytes))
            or len(vector) != dimensions
        ):
            raise EmbeddingProviderError(message)
        row = []
        for coordinate in vector:
            if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                raise EmbeddingProviderError(message)
            try:
                value = float(coordinate)
            except (OverflowError, ValueError):
                raise EmbeddingProviderError(message) from None
            if not math.isfinite(value):
                raise EmbeddingProviderError(message)
            row.append(value)
        if not any(row):
            raise EmbeddingProviderError(message)
        owned.append(tuple(row))
    return tuple(owned)
