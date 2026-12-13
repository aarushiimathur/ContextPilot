import pytest
import numpy as np

from PIL import Image, ImageDraw

from contextpilot.encoders.image_encoder import (
    ImageEncoder
)


@pytest.fixture(scope="module")
def encoder():

    return ImageEncoder(
        device="cpu",
        batch_size=2
    )


@pytest.fixture
def sample_image(tmp_path):

    path = tmp_path / "sample.png"

    image = Image.new(
        "RGB",
        (224, 224),
        "white"
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (40, 40, 180, 180),
        fill="blue"
    )

    image.save(path)

    return path


def test_embedding_dimension(encoder):

    assert encoder.embedding_dimension == 1280


def test_single_embedding(
    encoder,
    sample_image
):

    embedding = encoder.encode(sample_image)

    assert embedding.shape == (1280,)


def test_batch_embedding(
    encoder,
    sample_image
):

    embeddings = encoder.encode_batch(
        [
            sample_image,
            sample_image,
            sample_image
        ]
    )

    assert embeddings.shape == (3, 1280)


def test_normalized_embedding(
    encoder,
    sample_image
):

    embedding = encoder.encode(sample_image)

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
        atol=1e-5
    )


def test_identical_images(
    encoder,
    sample_image
):

    embeddings = encoder.encode_batch(
        [sample_image, sample_image]
    )

    similarity = np.dot(
        embeddings[0],
        embeddings[1]
    )

    assert np.isclose(
        similarity,
        1.0,
        atol=1e-5
    )


def test_empty_batch(encoder):

    embeddings = encoder.encode_batch([])

    assert embeddings.shape == (0, 1280)


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        ImageEncoder(batch_size=0)
