"""Lazy CPU provider for the fixed local MiniLM model; no optional imports here."""

from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from rag_reliability_lab.embeddings import (
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
    validate_vectors,
)
from rag_reliability_lab.model_preparation import validate_prepared_model

ADAPTER_VERSION = "sentence-transformers-cpu-v1"
RUNTIME_PACKAGES = (
    "sentence-transformers",
    "torch",
    "numpy",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
)


class SentenceTransformerProvider:
    """Explicit local-model provider; construction never imports or loads ML code.

    Use a directory containing the fixed model's local files. Missing resources
    fail safely; no fallback model or download is attempted. A provider owns its
    loaded model and reuses it for subsequent encode calls.
    """

    def __init__(self, model_dir: Path | str) -> None:
        try:
            self._model_dir = Path(model_dir)
        except (TypeError, ValueError):
            raise EmbeddingProviderError(
                "A local model directory is required."
            ) from None
        self._settings = EmbeddingSettings()
        self._provenance = None
        self._model = None

    @property
    def provenance(self) -> EmbeddingProvenance:
        if self._provenance is None:
            try:
                versions = tuple(
                    (name, metadata.version(name)) for name in RUNTIME_PACKAGES
                )
            except Exception:
                raise EmbeddingProviderError(
                    "Semantic dependencies are unavailable; install the semantic extra."
                ) from None
            self._provenance = EmbeddingProvenance(
                self._settings, "sentence-transformers", ADAPTER_VERSION, versions
            )
        return self._provenance

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            if not self._model_dir.is_dir():
                raise EmbeddingProviderError("Local model files are unavailable.")
        except OSError:
            raise EmbeddingProviderError("Local model files are unavailable.") from None
        validate_prepared_model(self._model_dir)
        # Access actual installed versions before constructing expensive resources.
        self.provenance
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except Exception:
            raise EmbeddingProviderError(
                "Semantic dependencies are unavailable; install the semantic extra."
            ) from None
        try:
            model = SentenceTransformer(
                str(self._model_dir.resolve()),
                revision=self._settings.revision,
                device="cpu",
                backend="torch",
                local_files_only=True,
                trust_remote_code=False,
                token=False,
                model_kwargs={"use_safetensors": True},
                processor_kwargs={
                    "local_files_only": True,
                    "trust_remote_code": False,
                },
                config_kwargs={
                    "local_files_only": True,
                    "trust_remote_code": False,
                },
                prompts={},
                default_prompt_name=None,
            )
            model.to(device="cpu", dtype=torch.float32)
            model.max_seq_length = self._settings.max_sequence_length
            model.prompts = {}
            model.default_prompt_name = None
            model.eval()
            if model.get_embedding_dimension() != self._settings.dimensions:
                raise EmbeddingProviderError("Local model dimensions are incompatible.")
        except Exception:
            raise EmbeddingProviderError(
                "Unable to load the fixed local embedding model."
            ) from None
        self._model = model
        return model

    def encode(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if (
            not isinstance(texts, Sequence)
            or isinstance(texts, (str, bytes))
            or any(not isinstance(text, str) for text in texts)
        ):
            raise EmbeddingProviderError(
                "Embedding inputs must be an ordered sequence of strings."
            )
        texts = tuple(texts)
        if not texts:
            return ()
        model = self._load()
        try:
            output = model.encode(
                list(texts),
                batch_size=self._settings.batch_size,
                show_progress_bar=False,
                precision="float32",
                convert_to_numpy=True,
                convert_to_tensor=False,
                normalize_embeddings=True,
                device="cpu",
                prompt="",
                prompt_name=None,
            )
            # NumPy scalars/arrays are converted before the stdlib boundary.
            rows = output.tolist()
            return validate_vectors(
                rows, count=len(texts), dimensions=self._settings.dimensions
            )
        except Exception:
            raise EmbeddingProviderError(
                "Embedding inference failed or returned invalid vectors."
            ) from None
