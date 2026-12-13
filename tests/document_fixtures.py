"""Small synthetic documents for adapter and browser verification."""
import io
import sys
from pathlib import Path

import pymupdf
from docx import Document
from docx.shared import Inches
from PIL import Image, ImageDraw, ImageFont


def picture(scanned=False):
    image = Image.new("RGB", (900, 380), "white")
    draw = ImageDraw.Draw(image)
    if scanned:
        draw.text((45, 85), "Project scan identifier is ALDER 482.", fill="black",
                  font=ImageFont.load_default(size=38))
    else:
        draw.rectangle((80, 170, 285, 280), fill="#239285")
        draw.rectangle((350, 105, 555, 280), fill="#3169a8")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def pdf(path, *, features=True, scanned=False, blank=False, locked=False, uncertain=False):
    with pymupdf.open() as document:
        page = document.new_page(width=620, height=720)
        if scanned:
            page.insert_image(pymupdf.Rect(20, 20, 600, 260), stream=picture(scanned=True))
        elif not blank:
            page.insert_text((50, 60), "Project Meridian", fontsize=20)
            page.insert_text((50, 90), "The PDF records the project codename as Meridian.", fontsize=12)
            if features:
                page.insert_image(pymupdf.Rect(60, 104, 250, 185), stream=picture())
                for y in range(210, 291, 20):
                    page.draw_line((50, y), (300, y))
                for x in (50, 180, 300):
                    page.draw_line((x, 210), (x, 290))
                for row, (left, right) in enumerate([
                    ("Revenue", "Revenue" if uncertain else "Currency"), ("10.25", "USD"), ("20.35", "USD"), ("", "USD"),
                ]):
                    page.insert_text((58, 224 + 20 * row), left, fontsize=11)
                    page.insert_text((188, 224 + 20 * row), right, fontsize=11)
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": "fixture-password"} if locked else {}
        document.save(path, **options)


def docx(path, *, blank=False, features=True):
    document = Document()
    if not blank:
        document.add_heading("Meridian project memo", 1)
        document.add_paragraph("The Word memo confirms that Meridian uses cash basis accounting.")
        if features:
            document.add_picture(io.BytesIO(picture()), width=Inches(1.8))
            table = document.add_table(rows=0, cols=2)
            for values in [("Revenue", "Currency"), ("10.25", "USD"), ("20.35", "USD"), ("", "USD")]:
                for cell, value in zip(table.add_row().cells, values, strict=True):
                    cell.text = value
        document.add_paragraph("The memo was approved by the project board.")
    document.save(path)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    pdf(directory / "meridian_report.pdf", features=False)
    docx(directory / "meridian_memo.docx")
