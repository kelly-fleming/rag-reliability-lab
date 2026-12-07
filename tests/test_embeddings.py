"""Contract regression cases using explicit test-fixture provenance only."""

from dataclasses import FrozenInstanceError, fields, replace

import pytest

from rag_reliability_lab.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProvenance,
    EmbeddingProviderError,
    EmbeddingSettings,
    document_embedding_text,
    validate_vectors,
)
from rag_reliability_lab.models import Document


def test_fixed_settings_and_immutability():
    settings = EmbeddingSettings()
    assert settings.model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert (settings.dimensions, settings.max_sequence_length) == (384, 256)
    assert (settings.backend, settings.dtype, settings.batch_size) == (
        "cpu",
        "float32",
        8,
    )
    assert settings.normalize and not settings.trust_remote_code
    assert settings.prompt is None
    with pytest.raises(FrozenInstanceError):
        settings.dimensions = 2
    for field in fields(settings):
        with pytest.raises(EmbeddingConfigurationError):
            replace(settings, **{field.name: object()})
    with pytest.raises(EmbeddingConfigurationError):
        replace(settings, normalize=1)


def test_provenance_owns_runtime_versions():
    versions = [["fixture", "1"]]
    provenance = EmbeddingProvenance(EmbeddingSettings(), "test-fixture", "1", versions)
    versions[0][1] = "2"
    assert provenance.runtime_versions == (("fixture", "1"),)
    with pytest.raises(FrozenInstanceError):
        provenance.adapter_version = "2"


@pytest.mark.parametrize(
    "changes",
    [
        {"provider_kind": "unknown"},
        {"settings": None},
        {"adapter_version": "/private/path"},
        {"runtime_versions": [("fixture", "1"), ("fixture", "2")]},
        {"runtime_versions": [("fixture",)]},
        {"runtime_versions": [("fixture", "")]},
        {"runtime_versions": None},
        {"runtime_versions": ["ab"]},
        {"runtime_versions": [b"ab"]},
        {"runtime_versions": [{"a": "1", "b": "2"}]},
    ],
)
def test_invalid_provenance(changes):
    arguments = dict(
        settings=EmbeddingSettings(),
        provider_kind="test-fixture",
        adapter_version="1",
        runtime_versions=(),
    )
    arguments.update(changes)
    with pytest.raises(EmbeddingConfigurationError):
        EmbeddingProvenance(**arguments)


def test_exact_text_recipe_excludes_identity_and_tags():
    first = Document("one", " Title ", "Body\n", ("secret-tag",))
    second = Document("two", first.title, first.body, ())
    assert document_embedding_text(first) == " Title \n\nBody\n"
    assert document_embedding_text(first) == document_embedding_text(second)
    assert EmbeddingSettings().text_recipe_version == "title-body-v1"
    with pytest.raises(EmbeddingError):
        document_embedding_text(None)


def test_vector_boundary_preserves_order_and_owns_output():
    vectors = [[1, 0], [0, -1]]
    result = validate_vectors(vectors, count=2, dimensions=2)
    vectors[0][0] = 9
    assert result == ((1.0, 0.0), (0.0, -1.0))
    assert validate_vectors([], count=0, dimensions=384) == ()
    assert validate_vectors([[1e308, 1e308]], count=1, dimensions=2)


@pytest.mark.parametrize(
    "vectors",
    [
        [],
        [[1]],
        [[1, 0], [0, 1]],
        [[0, 0]],
        [[True, 0]],
        [[float("nan"), 1]],
        [[float("inf"), 1]],
        [["1", 0]],
        [[10**1000, 0]],
        "xx",
        ["xx"],
        None,
    ],
)
def test_invalid_vector_output_fails_safely(vectors):
    with pytest.raises(
        EmbeddingProviderError, match="^Embedding provider returned invalid vectors.$"
    ):
        validate_vectors(vectors, count=1, dimensions=2)


@pytest.mark.parametrize("count,dimensions", [(True, 2), (-1, 2), (1, 0), (1, True)])
def test_invalid_shape_requirements(count, dimensions):
    with pytest.raises(EmbeddingConfigurationError):
        validate_vectors([], count=count, dimensions=dimensions)
