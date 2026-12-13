import pytest
import torch

from PIL import Image

from contextpilot.preprocessing.image_processor import (
    ImageProcessor
)


@pytest.fixture
def sample_image(tmp_path):

    path = tmp_path / "sample.png"

    Image.new(
        "RGB",
        (640, 480),
        "blue"
    ).save(path)

    return path


def test_load_image(sample_image):

    processor = ImageProcessor()

    image = processor.load_image(sample_image)

    assert image.mode == "RGB"
    assert image.size == (640, 480)


def test_tensor_shape(sample_image):

    processor = ImageProcessor()

    tensor = processor.preprocess(sample_image)

    assert tensor.shape == (3, 224, 224)


def test_tensor_dtype(sample_image):

    processor = ImageProcessor()

    tensor = processor.preprocess(sample_image)

    assert tensor.dtype == torch.float32


def test_grayscale_conversion(tmp_path):

    path = tmp_path / "gray.png"

    Image.new(
        "L",
        (100, 100),
        128
    ).save(path)

    processor = ImageProcessor()

    assert processor.load_image(path).mode == "RGB"


def test_rgba_conversion(tmp_path):

    path = tmp_path / "rgba.png"

    Image.new(
        "RGBA",
        (100, 100),
        (255, 0, 0, 0)
    ).save(path)

    processor = ImageProcessor()

    image = processor.load_image(path)

    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)


def test_batch_preprocessing(sample_image):

    processor = ImageProcessor()

    batch = processor.preprocess_batch(
        [sample_image, sample_image]
    )

    assert batch.shape == (2, 3, 224, 224)


def test_empty_batch():

    processor = ImageProcessor()

    batch = processor.preprocess_batch([])

    assert batch.shape == (0, 3, 224, 224)


def test_missing_image():

    processor = ImageProcessor()

    with pytest.raises(FileNotFoundError):

        processor.load_image(
            "nonexistent_image.png"
        )


def test_corrupted_image(tmp_path):

    path = tmp_path / "corrupted.png"

    path.write_text("Not an image")

    processor = ImageProcessor()

    with pytest.raises(ValueError):

        processor.load_image(path)


def test_image_info(sample_image):

    processor = ImageProcessor()

    info = processor.get_image_info(
        sample_image
    )

    assert info["width"] == 640
    assert info["height"] == 480
    assert info["size_bytes"] > 0
