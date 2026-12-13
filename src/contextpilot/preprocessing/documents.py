"""Local document adapters. The API runs the parser in a short-lived process."""
import io
import json
import re
import statistics
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps


DOCUMENT_FORMATS = {".pdf", ".docx"}
MAX_PIXELS = 12_000_000


class DocumentError(ValueError):
    def __init__(self, code, message, status=422):
        super().__init__(message)
        self.code, self.status = code, status


class Extraction:
    def __init__(self, directory, limits):
        self.directory = directory
        self.limits = limits
        self.size = 0
        self.parts = {"texts": [], "images": [], "tables": [], "warnings": [], "pages": None}

    def charge(self, size):
        self.size += size
        if self.size > self.limits["content_bytes"]:
            raise DocumentError("document_content_limit", "Extracted document content exceeds the configured limit.", 413)

    def add(self, kind, value):
        self.charge(len(json.dumps(value, ensure_ascii=False).encode("utf-8")))
        self.parts[kind].append(value)

    def text(self, text, location):
        if text.strip():
            self.add("texts", {"text": text.strip(), "location": location})

    def warn(self, message):
        if message not in self.parts["warnings"]:
            self.add("warnings", message)

    def image(self, data, location, caption):
        if len(self.parts["images"]) >= self.limits["images"]:
            self.warn("Additional document images exceeded the extraction limit and were omitted.")
            return
        try:
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                    self.warn("An oversized or animated document image was omitted.")
                    return
                buffer = io.BytesIO()
                ImageOps.exif_transpose(image).convert("RGB").save(buffer, format="PNG")
        except (OSError, ValueError, Image.DecompressionBombError):
            self.warn("An embedded image could not be decoded.")
            return
        data = buffer.getvalue()
        self.charge(len(data))
        name = f"image-{len(self.parts['images']) + 1}.png"
        (self.directory / name).write_bytes(data)
        self.add("images", {"asset": name, "location": location, "caption": caption, "bytes": len(data)})

    def table(self, cells, location):
        if len(cells) < 2 or len(cells) > 20_001 or not cells[0] or len(cells[0]) > 100:
            return False
        header = [str(value or "").strip() for value in cells[0]]
        if not all(header) or len({value.casefold() for value in header}) != len(header):
            return False
        if any(len(row) != len(header) for row in cells):
            return False
        rows = [[value.strip() if value and value.strip() else None for value in row] for row in cells[1:]]
        if not any(any(value is not None for value in row) for row in rows):
            return False
        self.add("tables", {"headers": header, "rows": rows, "location": location})
        return True


def _render(page, clip=None):
    import pymupdf

    rect = (clip & page.rect) if clip is not None else page.rect
    if rect.is_empty or rect.is_infinite:
        raise ValueError("Invalid page area")
    scale = min(2, (5_000_000 / max(1, rect.width * rect.height)) ** .5)
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False).tobytes("png")


def _pdf_tables(page, extraction, number):
    import pymupdf

    # Bound vector work and prefer explicit grid lines for numerical evidence.
    drawings = page.get_drawings()
    if len(drawings) > 1500 or sum(len(path["items"]) for path in drawings) > 6000:
        extraction.warn(f"Page {number}: complex vector content was not analyzed for tables or charts.")
        return [], []
    accepted = []
    if drawings:
        try:
            tables = page.find_tables(strategy="lines_strict", paths=drawings).tables
            for index, table in enumerate(tables, 1):
                location = {"page": number, "table": index}
                # Missing geometry is characteristic of merged or inferred cells.
                cells = table.extract()
                if all(cell is not None for cell in table.cells) and extraction.table(cells, location):
                    accepted.append(pymupdf.Rect(table.bbox))
                else:
                    extraction.warn(f"Page {number}, table {index}: uncertain grid; available native text was retained.")
        except DocumentError:
            raise
        except (ValueError, RuntimeError, IndexError, TypeError):
            extraction.warn(f"Page {number}: table detection failed; available native text was retained.")
    return accepted, drawings


def extract_pdf(source, extraction, ocr_factory=None):
    import pymupdf

    with source.open("rb") as stream:
        if b"%PDF-" not in stream.read(1024):
            raise DocumentError("invalid_document", "The upload does not have a PDF signature.")
    with pymupdf.open(source, filetype="pdf") as document:
        if not document.is_pdf or document.is_repaired:
            raise DocumentError("invalid_document", "The PDF is corrupted or unsupported.")
        if document.needs_pass:
            raise DocumentError("encrypted_pdf", "Open or decrypt the PDF before uploading it.")
        extraction.parts["pages"] = document.page_count
        if document.page_count > extraction.limits["pdf_pages"]:
            raise DocumentError("pdf_page_limit", "The PDF exceeds the configured page limit.", 413)
        ocr = None
        for page in document:
            number = page.number + 1
            tables, drawings = _pdf_tables(page, extraction, number)
            blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT, sort=True)["blocks"]
            sizes = [span["size"] for block in blocks for line in block.get("lines", []) for span in line["spans"]
                     if span["text"].strip()]
            typical = statistics.median(sizes) if sizes else 0
            native = False
            for index, block in enumerate(blocks, 1):
                visible = []
                for line in block.get("lines", []):
                    rect = pymupdf.Rect(line["bbox"])
                    if any((rect & table).get_area() >= .92 * rect.get_area() for table in tables):
                        continue
                    visible.append("".join(span["text"] for span in line["spans"]))
                text = "\n".join(visible).strip()
                if text:
                    native = True
                    heading = typical and any(span["size"] >= typical * 1.2
                                              for line in block.get("lines", []) for span in line["spans"])
                    extraction.text(text, {"page": number, "block": index, "kind": "heading" if heading else "paragraph",
                                           "method": "native"})
            images = page.get_image_info(xrefs=True)
            if not (native or tables) and (images or drawings):
                data = _render(page)
                scan = extraction.directory / "scan.png"
                try:
                    if extraction.limits["ocr"]:
                        if ocr is None:
                            if ocr_factory is None:
                                from contextpilot.preprocessing.ocr import OCRExtractor

                                ocr_factory = OCRExtractor
                            ocr = ocr_factory()
                        if ocr.is_available():
                            scan.write_bytes(data)
                            text = ocr.extract(scan)
                            if text.strip():
                                extraction.text(text, {"page": number, "block": 1, "kind": "paragraph", "method": "ocr"})
                                continue
                    extraction.warn(f"Page {number}: no OCR text was available; retained the page image.")
                except (RuntimeError, OSError, ValueError):
                    extraction.warn(f"Page {number}: OCR failed; retained the page image.")
                finally:
                    scan.unlink(missing_ok=True)
                extraction.image(data, {"page": number, "kind": "scan"}, f"Scanned PDF page {number}")
                continue
            for index, image in enumerate(images, 1):
                if image["width"] * image["height"] > MAX_PIXELS:
                    extraction.warn(f"Page {number}: an oversized embedded image was omitted.")
                    continue
                if len(extraction.parts["images"]) >= extraction.limits["images"]:
                    extraction.warn("Additional document images exceeded the extraction limit and were omitted.")
                    break
                rect = pymupdf.Rect(image["bbox"])
                if any((rect & table).get_area() >= .9 * rect.get_area() for table in tables):
                    continue
                xref = image["xref"]
                asset = document.extract_image(xref) if xref else None
                extraction.image(asset["image"] if asset else _render(page, rect),
                                 {"page": number, "image": index, "kind": "embedded"},
                                 f"PDF page {number} embedded image {index}")
            if native and drawings:
                try:
                    figures = page.cluster_drawings(drawings=drawings)
                except (RuntimeError, ValueError, TypeError):
                    extraction.warn(f"Page {number}: vector figure detection failed.")
                    figures = []
                for index, rect in enumerate(figures, 1):
                    if len(extraction.parts["images"]) >= extraction.limits["images"]:
                        break
                    if rect.width < 44 or rect.height < 32 or any((rect & table).get_area() for table in tables):
                        continue
                    if sum(len(path["items"]) for path in drawings if rect.contains(path["rect"].tl)) < 4:
                        continue
                    clip = pymupdf.Rect(rect.x0 - 12, rect.y0 - 12, rect.x1 + 12, rect.y1 + 12)
                    extraction.image(_render(page, clip), {"page": number, "image": index, "kind": "vector figure"},
                                     f"PDF page {number} vector figure {index}")


def _check_docx(source, maximum):
    with ZipFile(source) as archive:
        members = archive.infolist()
        if len(members) > 1024 or sum(entry.file_size for entry in members) > maximum:
            raise DocumentError("docx_expanded_limit", "The expanded Word archive exceeds the configured limit.", 413)
        names = {member.filename for member in members}
        for member in members:
            name = PurePosixPath(member.filename)
            if (member.flag_bits & 1 or name.is_absolute() or ".." in name.parts
                    or "\\" in member.filename or (name.parts and ":" in name.parts[0])):
                raise DocumentError("invalid_document", "The Word archive contains unsupported entries.")
        if len(names) != len(members) or not {"[Content_Types].xml", "word/document.xml"} <= names:
            raise DocumentError("invalid_document", "The upload is not a supported Word document.")


def extract_docx(source, extraction):
    from docx import Document
    from docx.text.paragraph import Paragraph

    _check_docx(source, extraction.limits["docx_expanded_bytes"])
    document = Document(source)

    def paragraph_images(paragraph, location):
        for index, element in enumerate(paragraph._p.xpath(".//a:blip"), 1):
            identifier = element.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
            relation = paragraph.part.rels.get(identifier)
            if relation is None or relation.is_external:
                extraction.warn("An external or unavailable Word image was omitted.")
                continue
            extraction.image(relation.target_part.blob, {**location, "image": index, "kind": "embedded"},
                             "Word embedded image")

    table_index = 0
    for index, element in enumerate(document.iter_inner_content(), 1):
        if isinstance(element, Paragraph):
            style = element.style.name if element.style else ""
            location = {"block": index, "kind": "heading" if style.startswith(("Heading", "Title")) else "paragraph"}
            extraction.text(element.text, location)
            paragraph_images(element, location)
            continue
        table_index += 1
        location = {"block": index, "table": table_index}
        entries = []
        seen = set()
        merged = False
        for row in element.rows:
            values = []
            for cell in row.cells:
                if cell._tc in seen:
                    merged = True
                    continue
                seen.add(cell._tc)
                values.append(cell.text)
                merged = merged or bool(cell.tables)
                for paragraph in cell.paragraphs:
                    paragraph_images(paragraph, {**location, "row": len(entries) + 1, "column": len(values)})
            entries.append(values)
        if merged or not extraction.table(entries, location):
            extraction.text("\n".join(" | ".join(row) for row in entries), {**location, "kind": "table text"})
            extraction.warn(f"Word table {table_index}: uncertain headers or merged cells; retained available text.")


def extract_document(source, directory, limits, ocr_factory=None):
    extraction = Extraction(directory, limits)
    if source.suffix.lower() == ".pdf":
        extract_pdf(source, extraction, ocr_factory)
    elif source.suffix.lower() == ".docx":
        extract_docx(source, extraction)
    else:
        raise DocumentError("invalid_document", "Use a PDF or DOCX document.")
    if not any(extraction.parts[key] for key in ("texts", "images", "tables")):
        raise DocumentError("empty_document", "The document contains no usable text, images, or tables.")
    return extraction.parts


def main():
    source, directory, raw_limits = sys.argv[1:]
    directory = Path(directory)
    try:
        data = extract_document(Path(source), directory, json.loads(raw_limits))
    except DocumentError as error:
        data = {"error": {"code": error.code, "message": str(error), "status": error.status}}
    except Exception:
        data = {"error": {"code": "invalid_document", "message": "The document is malformed or unsupported.", "status": 422}}
    (directory / "extraction.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
