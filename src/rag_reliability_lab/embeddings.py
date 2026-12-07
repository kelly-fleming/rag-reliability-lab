"""Opt-in embedding-provider contract and strict, local vector validation.

Importing this module does not load a model or access the network. Providers are
supplied explicitly; v0.1 BM25 retrieval does not depend on this module.
"""

import math
from collections.abc import Sequence
from typing import Protocol


class EmbeddingError(ValueError):
    """Safe embedding validation failure (no source text or local paths)."""


class EmbeddingProvider(Protocol):
    """An injected, local-only encoder with an identifiable model/revision."""

    model_id: str

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one nonzero fixed-dimension vector for each supplied text."""
        ...


def validate_vector(
    values: Sequence[float], *, dimension: int | None = None
) -> tuple[float, ...]:
    """Return a finite, nonzero numeric vector with an optional fixed dimension."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise EmbeddingError("Embedding vector must be a sequence of numbers.")
    if len(values) == 0 or len(values) > 4096:
        raise EmbeddingError("Embedding dimension must be between 1 and 4096.")
    if dimension is not None and len(values) != dimension:
        raise EmbeddingError("Embedding dimension does not match the index.")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingError("Embedding components must be finite numbers.")
        try:
            component = float(value)
        except (OverflowError, ValueError):
            raise EmbeddingError(
                "Embedding components must be finite numbers."
            ) from None
        if not math.isfinite(component):
            raise EmbeddingError("Embedding components must be finite numbers.")
        result.append(component)
    if not any(item != 0 for item in result):
        raise EmbeddingError("Embedding vectors must have nonzero length.")
    return tuple(result)


def encode_validated(
    provider: EmbeddingProvider, texts: Sequence[str]
) -> tuple[tuple[float, ...], ...]:
    """Call a supplied provider and verify model identity, shape and finiteness."""
    model_id = getattr(provider, "model_id", None)
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 256:
        raise EmbeddingError("Embedding provider requires a stable model identity.")
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise EmbeddingError("Embedding input must be a sequence of text strings.")
    if not 1 <= len(texts) <= 10000:
        raise EmbeddingError("Embedding batch must contain between 1 and 10000 texts.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise EmbeddingError("Embedding inputs must be nonempty text strings.")
    try:
        raw = provider.encode(tuple(texts))
    except Exception:
        raise EmbeddingError("Local embedding provider failed.") from None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise EmbeddingError("Embedding provider returned an invalid vector batch.")
    if len(raw) != len(texts):
        raise EmbeddingError("Embedding provider returned the wrong vector count.")
    dimension = None
    vectors = []
    for values in raw:
        vector = validate_vector(values, dimension=dimension)
        dimension = len(vector)
        vectors.append(vector)
    return tuple(vectors)
