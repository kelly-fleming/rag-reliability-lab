"""Model-free embedding-provider validation tests."""

import math

import pytest

from rag_reliability_lab.embeddings import (
    EmbeddingError,
    encode_validated,
    validate_vector,
)


class FakeProvider:
    model_id = "fixture-v1"

    def __init__(self, output):
        self.output = output
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return self.output


def test_validate_vector_returns_immutable_finite_values():
    assert validate_vector([3, 4.5], dimension=2) == (3.0, 4.5)


@pytest.mark.parametrize(
    "vector",
    [[], [0, 0], [True, 0], [float("nan")], [float("inf")], ["1"], [10**400]],
)
def test_validate_vector_rejects_bad_components(vector):
    with pytest.raises(EmbeddingError):
        validate_vector(vector)


def test_validate_vector_rejects_dimensions():
    with pytest.raises(EmbeddingError, match="dimension"):
        validate_vector([1, 2], dimension=3)


def test_provider_is_opt_in_and_returned_batch_is_immutable():
    provider = FakeProvider([[1, 0], [0, 1]])
    result = encode_validated(provider, ["one", "two"])
    assert result == ((1.0, 0.0), (0.0, 1.0))
    assert provider.calls == [("one", "two")]
    assert math.isfinite(result[0][0])


@pytest.mark.parametrize(
    "output",
    [[[1, 0]], [[1, 0], [1, 0, 0]], [[1, 0], [0, 0]], [[1, 0], ["x", 1]]],
)
def test_provider_rejects_bad_shapes(output):
    with pytest.raises(EmbeddingError):
        encode_validated(FakeProvider(output), ["one", "two"])


def test_provider_rejects_invalid_input_and_model_id():
    provider = FakeProvider([[1, 0]])
    provider.model_id = " "
    with pytest.raises(EmbeddingError, match="model identity"):
        encode_validated(provider, ["one"])
    provider.model_id = "fixture-v1"
    for texts in ([], [" "], ["one", ""], "one"):
        with pytest.raises(EmbeddingError):
            encode_validated(provider, texts)


def test_provider_failure_does_not_leak_sensitive_exception():
    class Broken:
        model_id = "fixture"

        def encode(self, texts):
            raise RuntimeError("hidden/private/path")

    with pytest.raises(
        EmbeddingError, match="Local embedding provider failed"
    ) as error:
        encode_validated(Broken(), ["one"])
    assert "hidden/private/path" not in str(error.value)
