"""Explicit local retriever construction shared by application adapters."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rag_reliability_lab.embeddings import EmbeddingError, EmbeddingProvider
from rag_reliability_lab.models import Document
from rag_reliability_lab.retrieval import (
    BM25Retriever,
    PreparedRetriever,
    RetrievalError,
)


class RuntimeConfigurationError(RetrievalError):
    """Safe invalid or conflicting algorithm/resource configuration."""


@dataclass(frozen=True, slots=True)
class RetrievalConfiguration:
    """Server/caller-owned local paths; construction performs no resource I/O."""

    algorithm: str = "bm25"
    model_dir: Path | str | None = field(default=None, repr=False)
    cache_dir: Path | str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, str) or self.algorithm not in (
            "bm25",
            "semantic",
        ):
            raise RuntimeConfigurationError("Unsupported retrieval algorithm.")
        if self.algorithm == "bm25" and (
            self.model_dir is not None or self.cache_dir is not None
        ):
            raise RuntimeConfigurationError(
                "Model and cache directories require semantic retrieval."
            )
        if self.algorithm == "semantic" and self.model_dir is None:
            raise RuntimeConfigurationError(
                "Semantic retrieval requires a prepared model directory."
            )
        for name in ("model_dir", "cache_dir"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (str, Path)) or not str(value).strip():
                    raise RuntimeConfigurationError(
                        "Retrieval resource directories must be local paths."
                    )
                object.__setattr__(self, name, Path(value))


def select_configuration(
    algorithm: str, configuration: RetrievalConfiguration | None
) -> RetrievalConfiguration:
    """Use configuration when provided; algorithm is the shorthand otherwise."""
    if configuration is not None:
        if not isinstance(configuration, RetrievalConfiguration):
            raise RuntimeConfigurationError("Invalid retrieval configuration.")
        if algorithm != "bm25":
            raise RuntimeConfigurationError(
                "Use a configuration or an algorithm selection, not both."
            )
        return configuration
    return RetrievalConfiguration(algorithm=algorithm)


def build_retriever(
    corpus: Iterable[Document],
    *,
    configuration: RetrievalConfiguration | None = None,
    provider_factory: Callable[[Path], EmbeddingProvider] | None = None,
    fixture_dirs: Sequence[Path | str] = (),
) -> PreparedRetriever:
    """Build one owned index; semantic resource errors never trigger fallback.

    A supplied provider factory is explicit dependency injection, including test
    fixtures. It does not bypass prepared-model integrity or cache protections.
    Reuse the returned index for a batch; this layer has no ambient singleton.
    """
    config = configuration if configuration is not None else RetrievalConfiguration()
    if not isinstance(config, RetrievalConfiguration):
        raise RuntimeConfigurationError("Invalid retrieval configuration.")
    if config.algorithm == "bm25":
        if provider_factory is not None:
            raise RuntimeConfigurationError(
                "Embedding providers require semantic retrieval."
            )
        return BM25Retriever(corpus)
    if provider_factory is not None and not callable(provider_factory):
        raise RuntimeConfigurationError("Embedding provider factory must be callable.")

    from rag_reliability_lab.model_preparation import validate_prepared_model
    from rag_reliability_lab.semantic import SemanticError, SemanticRetriever
    from rag_reliability_lab.vector_cache import DocumentVectorCache

    cache = None
    if config.cache_dir is not None:
        cache = DocumentVectorCache(
            config.cache_dir, model_dir=config.model_dir, fixture_dirs=fixture_dirs
        )
        cache.validate_location()
    validate_prepared_model(config.model_dir)
    if provider_factory is None:
        from rag_reliability_lab.sentence_transformer_adapter import (
            SentenceTransformerProvider,
        )

        provider_factory = SentenceTransformerProvider
    try:
        provider = provider_factory(config.model_dir)
    except EmbeddingError:
        raise
    except Exception:
        raise SemanticError("Embedding provider construction failed.") from None
    return SemanticRetriever(corpus, provider=provider, cache=cache)
