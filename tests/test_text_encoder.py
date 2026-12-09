import pytest
import numpy as np

from contextpilot.encoders.text_encoder import TextEncoder


@pytest.fixture(scope="module")
def encoder():
    return TextEncoder()


def test_embedding_dimension(encoder):
    assert encoder.embedding_dimension == 768


def test_single_embedding(encoder):
    embedding = encoder.encode("Renewable energy")

    assert embedding.shape == (768,)


def test_batch_embeddings(encoder):
    embeddings = encoder.encode_batch([
        "Solar energy",
        "Wind energy",
        "Java programming"
    ])

    assert embeddings.shape == (3, 768)


def test_normalized_embedding(encoder):
    embedding = encoder.encode("Renewable energy")

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5
    )


def test_identical_text(encoder):
    embeddings = encoder.encode_batch([
        "Solar energy is renewable.",
        "Solar energy is renewable."
    ])

    assert np.allclose(
        embeddings[0],
        embeddings[1],
        atol=1e-5
    )


def test_semantic_similarity(encoder):
    embeddings = encoder.encode_batch([
        "What are the benefits of solar energy?",
        "Solar power reduces greenhouse gas emissions.",
        "Java supports object-oriented programming."
    ])

    relevant = np.dot(embeddings[0], embeddings[1])
    irrelevant = np.dot(embeddings[0], embeddings[2])

    assert relevant > irrelevant


def test_empty_text(encoder):
    with pytest.raises(ValueError):
        encoder.encode("   ")


def test_empty_batch(encoder):
    embeddings = encoder.encode_batch([])

    assert embeddings.shape == (0, 768)


def test_invalid_batch(encoder):
    with pytest.raises(ValueError):
        encoder.encode_batch(["Solar energy", ""])


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        TextEncoder(batch_size=0)
