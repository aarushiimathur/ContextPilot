import shutil
from pathlib import Path

import pytesseract

from contextpilot.preprocessing.image_processor import ImageProcessor


class OCRExtractor:

    def __init__(self, executable=None, processor=None):

        self.processor = processor or ImageProcessor()

        windows_path = Path(
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        if executable:
            pytesseract.pytesseract.tesseract_cmd = str(executable)

        elif shutil.which("tesseract"):
            pytesseract.pytesseract.tesseract_cmd = (
                shutil.which("tesseract")
            )

        elif windows_path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(windows_path)

    def is_available(self):

        try:
            pytesseract.get_tesseract_version()
            return True

        except (
            pytesseract.TesseractNotFoundError,
            OSError
        ):
            return False

    def extract(self, image_path):

        image = self.processor.load_image(image_path)

        return pytesseract.image_to_string(
            image,
            config="--psm 11",
            timeout=30
        ).strip()
