import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from contextpilot.preprocessing.image_processor import ImageProcessor


class ImageCompressor:

    def __init__(
        self,
        output_dir="data/optimized_images",
        processor=None
    ):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.processor = processor or ImageProcessor()

    def compress(self, image_path):

        source = Path(image_path)

        original_size = source.stat().st_size

        image = self.processor.load_image(source)

        candidates = []

        # Lossless PNG optimization

        png_buffer = io.BytesIO()

        image.save(
            png_buffer,
            format="PNG",
            optimize=True
        )

        candidates.append(
            ("png", png_buffer.getvalue())
        )

        # Lossless WebP optimization

        webp_buffer = io.BytesIO()

        try:

            image.save(
                webp_buffer,
                format="WEBP",
                lossless=True,
                method=6
            )

            candidates.append(
                ("webp", webp_buffer.getvalue())
            )

        except (OSError, ValueError):
            pass

        extension, content = min(
            candidates,
            key=lambda item: len(item[1])
        )

        if len(content) >= original_size:

            return {
                "path": source,
                "original_size_bytes": original_size,
                "optimized_size_bytes": original_size
            }

        digest = hashlib.sha256(content).hexdigest()

        destination = (
            self.output_dir
            / f"{digest}.{extension}"
        )

        destination.write_bytes(content)

        return {
            "path": destination,
            "original_size_bytes": original_size,
            "optimized_size_bytes": len(content)
        }

    def compress_adaptive(self, source, *, max_edge=None, quality=88, ocr=None, protect=True):
        original = self.compress(source.path)
        original["method"] = "lossless" if original["path"] != source.path else "original"
        if max_edge is None or protect:
            return original
        # Resampling is available only for source-declared photos.
        if source.metadata.get("kind") != "photo" or source.extracted_text:
            return {**original, "fallback": "content may require original resolution"}
        if not 256 <= max_edge or not 1 <= quality <= 100:
            raise ValueError("Image edge must be at least 256 and quality must be 1–100")
        image = self.processor.load_image(source.path)
        if max(image.size) <= max_edge:
            return original
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
        content = buffer.getvalue()
        if len(content) >= original["optimized_size_bytes"]:
            return {**original, "fallback": "resampling did not reduce disk bytes"}
        if ocr is not None and ocr.is_available():
            try:
                with TemporaryDirectory() as temp:
                    trial = Path(temp, "trial.jpg")
                    trial.write_bytes(content)
                    baseline = " ".join(ocr.extract(source.path).split())
                    after = " ".join(ocr.extract(trial).split())
            except (RuntimeError, ValueError, OSError):
                return {**original, "fallback": "OCR verification failed"}
            if baseline != after or (not baseline and source.metadata.get("text_free") is not True):
                return {**original, "fallback": "OCR could not verify readability"}
        elif source.metadata.get("text_free") is not True:
            return {**original, "fallback": "OCR unavailable and source does not declare a text-free photo"}
        digest = hashlib.sha256(content).hexdigest()
        destination = self.output_dir / f"{digest}.jpg"
        destination.write_bytes(content)
        return {
            **original, "path": destination, "optimized_size_bytes": len(content),
            "method": "resized_jpeg", "dimensions": image.size,
        }
