import io
import json
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, RLock
from uuid import UUID, uuid4, uuid5
from zipfile import ZipFile

from PIL import Image
from pydantic import TypeAdapter

from contextpilot.api.errors import ApiError
from contextpilot.api.public import owner
from contextpilot.api.schemas import UploadResult
from contextpilot.preprocessing.documents import DOCUMENT_FORMATS
from contextpilot.preprocessing.table_loader import from_rows, load_table
from contextpilot.table_schemas import Cell, TableInput


IMAGES = {".png": ("PNG", "image/png"), ".jpg": ("JPEG", "image/jpeg"),
          ".jpeg": ("JPEG", "image/jpeg"), ".webp": ("WEBP", "image/webp")}
TEXT = {".txt", ".md", ".markdown"}
TABLES = {".csv", ".json", ".xlsx"}
ROWS = TypeAdapter(list[tuple[Cell, ...]])


@dataclass
class StoredUpload:
    public: UploadResult
    path: Path
    expires: float
    mime: str | None = None
    text: str | None = None
    table: TableInput | None = None
    leases: int = 0
    document: dict | None = None
    assets: TemporaryDirectory | None = None
    asset_bytes: int = 0
    owner: bytes | None = None


def table_preview(table):
    return {
        "table_id": table.table_id, "columns": [column.name for column in table.columns],
        "row_count": len(table.rows), "rows": ROWS.dump_python(table.rows[:8], mode="json"),
    }


class UploadStore:
    def __init__(self, root, settings):
        self.root = root
        self.settings = settings
        self.items: dict[UUID, StoredUpload] = {}
        self.lock = RLock()
        self.size = 0
        self.pending = 0
        self.document_slot = BoundedSemaphore(1)
        self.ingestion_slot = BoundedSemaphore(1)

    def save(self, filename, data):
        if not data:
            raise ApiError(422, "empty_file", "Upload a non-empty file.")
        leaf = filename.replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(leaf).suffix.lower()
        if suffix not in (set(IMAGES) | TEXT | TABLES | DOCUMENT_FORMATS):
            raise ApiError(415, "file_type", "Use TXT, Markdown, PNG, JPEG, WebP, CSV, XLSX, JSON records, PDF, or DOCX.")
        limit = self.settings.document_file_limit if suffix in DOCUMENT_FORMATS else self.settings.upload_limit
        if len(data) > limit:
            raise ApiError(413, "upload_too_large", "This file exceeds the upload limit.")
        name = re.sub(r"[^\w .()-]", "_", Path(leaf).stem).strip(" .")[:96] or "upload"
        identifier = uuid4()
        path = self.root / (identifier.hex + suffix)
        with self.lock:
            self.cleanup()
            if len(self.items) + self.pending >= self.settings.max_uploads or self.size + len(data) > self.settings.storage_limit:
                raise ApiError(429, "storage_full", "Upload storage is full. Delete unused files and retry.")
            self.pending += 1
            self.size += len(data)
        item = None
        committed = False
        try:
            try:
                path.write_bytes(data)
                item = self._read(identifier, name + suffix, path, suffix, data)
            except ApiError:
                raise
            except Exception as error:
                raise ApiError(422, "invalid_file", "The file contents do not match a supported format.") from error
            with self.lock:
                if self.size + item.asset_bytes > self.settings.storage_limit:
                    raise ApiError(429, "storage_full", "Upload storage is full. Delete unused files and retry.")
                item.owner = owner.get()
                self.items[identifier] = item
                self.size += item.asset_bytes
                committed = True
            return item.public
        finally:
            with self.lock:
                self.pending -= 1
                if not committed:
                    self.size -= len(data)
            if not committed:
                path.unlink(missing_ok=True)
                if item and item.assets:
                    item.assets.cleanup()

    def _read(self, identifier, filename, path, suffix, data):
        base = {"id": identifier, "filename": filename, "size": len(data)}
        expires = time.monotonic() + self.settings.upload_ttl
        if suffix in DOCUMENT_FORMATS:
            return self._read_document(base, path)
        if suffix in IMAGES:
            expected, mime = IMAGES[suffix]
            with Image.open(io.BytesIO(data)) as image:
                if image.format != expected or image.width * image.height > 20_000_000 or getattr(image, "is_animated", False):
                    raise ApiError(422, "invalid_image", "Use a static image in the declared format, up to 20 megapixels.")
                preview = {"width": image.width, "height": image.height}
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
            public = UploadResult(**base, kind="image", preview=preview,
                                  content_url=f"/api/v1/uploads/{identifier}/content")
            return StoredUpload(public, path, expires, mime=mime)
        if suffix != ".xlsx":
            decoded = data.decode("utf-8-sig")
            if any(ord(char) < 32 and char not in ("\r", "\n", "\t") for char in decoded):
                raise ValueError("Unexpected control characters")
        if suffix in TEXT:
            if not decoded.strip() or len(decoded) > 250_000:
                raise ApiError(422, "text_size", "Text uploads must contain 1 to 250,000 characters.")
            public = UploadResult(**base, kind="text", preview={"text": decoded[:500], "characters": len(decoded)})
            return StoredUpload(public, path, expires, text=decoded)
        if suffix == ".xlsx":
            with ZipFile(path) as book:
                members = book.infolist()
                if len(members) > 256 or sum(entry.file_size for entry in members) > 32 * 1024**2:
                    raise ApiError(413, "expanded_workbook_size", "The expanded workbook exceeds the safety limit.")
        table = load_table(path, table_id=Path(filename).stem, source=str(identifier),
                           max_rows=20_000, max_columns=100)
        public = UploadResult(**base, kind="table", preview=table_preview(table))
        return StoredUpload(public, path, expires, table=table)

    def _read_document(self, base, path):
        if not self.document_slot.acquire(blocking=False):
            raise ApiError(429, "document_busy", "Another document is being extracted. Retry shortly.")
        assets = None
        try:
            assets = TemporaryDirectory(prefix="document-", dir=self.root)
            directory = Path(assets.name)
            limits = {
                "pdf_pages": self.settings.document_pdf_pages,
                "images": self.settings.document_images,
                "content_bytes": self.settings.document_content_bytes,
                "docx_expanded_bytes": self.settings.document_docx_expanded_bytes,
                "ocr": self.settings.document_ocr,
            }
            try:
                subprocess.run(
                    [sys.executable, "-m", "contextpilot.preprocessing.documents",
                     str(path), str(directory), json.dumps(limits)],
                    check=True, timeout=self.settings.document_timeout, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.TimeoutExpired as error:
                raise ApiError(422, "document_timeout", "Document extraction exceeded the allotted time.") from error
            manifest = directory / "extraction.json"
            data = json.loads(manifest.read_text(encoding="utf-8"))
            manifest.unlink()
            if "error" in data:
                error = data["error"]
                raise ApiError(error["status"], error["code"], error["message"])
            identifier = base["id"]
            previews = []
            for index, table in enumerate(data["tables"], 1):
                table_id = f"{Path(base['filename']).stem[:48]}_{identifier.hex[:8]}_table_{index}"
                table["input"] = from_rows(table_id, table["headers"], table["rows"], source=str(identifier))
                previews.append({**table_preview(table["input"]), "location": table["location"]})
            for index, image in enumerate(data["images"], 1):
                image["id"] = str(uuid5(identifier, f"image-{index}"))
                image["url"] = f"/api/v1/uploads/{identifier}/images/{index}"
            preview = {
                "status": "extracted", "format": path.suffix[1:], "page_count": data["pages"],
                "text": "\n\n".join(block["text"][:500] for block in data["texts"][:5])[:1000],
                "text_count": len(data["texts"]), "image_count": len(data["images"]), "table_count": len(previews),
                "warnings": data["warnings"], "tables": previews,
            }
            return StoredUpload(
                UploadResult(**base, kind="document", preview=preview), path,
                time.monotonic() + self.settings.upload_ttl, document=data, assets=assets,
                asset_bytes=sum(image["bytes"] for image in data["images"]),
            )
        except Exception:
            if assets:
                assets.cleanup()
            raise
        finally:
            self.document_slot.release()

    @contextmanager
    def borrow(self, identifiers):
        with self.lock:
            self.cleanup()
            items = [self.items.get(identifier) for identifier in identifiers]
            if any(item is None or item.owner != owner.get() for item in items):
                raise ApiError(404, "upload_not_found", "An upload is missing or expired. Upload it again.")
            for item in items:
                item.leases += 1
        try:
            yield items
        finally:
            with self.lock:
                for item in items:
                    item.leases -= 1

    def delete(self, identifier):
        with self.lock:
            item = self.items.get(identifier)
            if item is None or item.owner != owner.get():
                raise ApiError(404, "upload_not_found", "The upload is missing or expired.")
            if item.leases:
                raise ApiError(409, "upload_in_use", "This upload is in use.")
            self._remove(identifier)

    def _remove(self, identifier):
        item = self.items[identifier]
        item.path.unlink(missing_ok=True)
        if item.assets:
            item.assets.cleanup()
        self.size -= item.public.size + item.asset_bytes
        self.items.pop(identifier)

    def cleanup(self):
        current = time.monotonic()
        with self.lock:
            for identifier, item in list(self.items.items()):
                if not item.leases and item.expires <= current:
                    self._remove(identifier)
