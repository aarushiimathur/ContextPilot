from pathlib import Path

import torch

from PIL import Image, ImageOps, UnidentifiedImageError

from torchvision.models import MobileNet_V2_Weights


class ImageProcessor:

    SUPPORTED_FORMATS = {
        "JPEG",
        "PNG",
        "WEBP",
        "BMP"
    }

    def __init__(
        self,
        max_file_size_mb=25,
        max_pixels=25_000_000
    ):

        if max_file_size_mb <= 0:
            raise ValueError(
                "Maximum file size must be positive"
            )

        if max_pixels <= 0:
            raise ValueError(
                "Maximum pixel count must be positive"
            )

        self.max_file_size_bytes = (
            max_file_size_mb * 1024 * 1024
        )

        self.max_pixels = max_pixels

        self.weights = MobileNet_V2_Weights.DEFAULT

        self.transform = self.weights.transforms()

    def load_image(self, image_path):

        path = Path(image_path)

        if not path.is_file():

            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        if path.stat().st_size > self.max_file_size_bytes:

            raise ValueError(
                "Image exceeds maximum file size"
            )

        try:

            with Image.open(path) as image:

                if image.format not in self.SUPPORTED_FORMATS:

                    raise ValueError(
                        f"Unsupported image format: {image.format}"
                    )

                width, height = image.size

                if width * height > self.max_pixels:

                    raise ValueError(
                        "Image exceeds maximum pixel count"
                    )

                image = ImageOps.exif_transpose(image)

                # Preserve transparent content on a white background

                if (
                    image.mode in ("RGBA", "LA")
                    or "transparency" in image.info
                ):

                    rgba = image.convert("RGBA")

                    background = Image.new(
                        "RGBA",
                        rgba.size,
                        (255, 255, 255, 255)
                    )

                    image = Image.alpha_composite(
                        background,
                        rgba
                    )

                return image.convert("RGB")

        except (UnidentifiedImageError, OSError) as error:

            raise ValueError(
                f"Invalid or corrupted image: {path}"
            ) from error

    def preprocess(self, image_path):

        image = self.load_image(image_path)

        return self.transform(image)

    def preprocess_batch(self, image_paths):

        if not image_paths:

            return torch.empty(
                (0, 3, 224, 224),
                dtype=torch.float32
            )

        tensors = [
            self.preprocess(path)
            for path in image_paths
        ]

        return torch.stack(tensors)

    def get_image_info(self, image_path):

        path = Path(image_path)

        image = self.load_image(path)

        width, height = image.size

        return {
            "path": str(path),
            "width": width,
            "height": height,
            "channels": 3,
            "mode": image.mode,
            "size_bytes": path.stat().st_size
        }
