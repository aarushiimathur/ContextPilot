import csv
import hashlib
import io
import json
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from urllib.parse import urlsplit

from PIL import Image

from contextpilot.api.config import Settings
from contextpilot.api.errors import ApiError
from contextpilot.api.schemas import OptimizeRequest, Options, UploadRef
from contextpilot.api.service import ModelPool, OptimizationService, available_slot
from contextpilot.api.uploads import IMAGES, TABLES, TEXT, UploadStore
from contextpilot.preprocessing.documents import DOCUMENT_FORMATS
from contextpilot.providers.ollama_provider import OllamaProvider
from contextpilot.streamlit_ui.public_gemini import (
    MAX_GENERATION_OUTPUT, MAX_GENERATION_WINDOW, PublicGemini, PublicGeminiQuota,
)


FORMATS = sorted(extension[1:] for extension in set(IMAGES) | TEXT | TABLES | DOCUMENT_FORMATS)
PROFILES = ("automatic", "fixed", "conservative", "balanced", "aggressive")
MAX_FILES = 8
MAX_BYTES = 12 * 1024**2
MAX_TEXT = 64_000
MAX_TOKENS = 4096
MAX_IMAGES = 6
MAX_OUTPUT = 512
RETENTION_SECONDS = 900
BENCHMARKS = {"Fast adaptive": "adaptive_fast", "Live smoke": "adaptive_smoke", "Structured data": "structured"}


class RateWindow:
    def __init__(self, count, interval=60):
        self.count = count
        self.interval = interval
        self.calls = deque()
        self.lock = Lock()

    def take(self):
        with self.lock:
            now = time.monotonic()
            while self.calls and now - self.calls[0] >= self.interval:
                self.calls.popleft()
            if len(self.calls) >= self.count:
                raise ApiError(429, "rate_limit", "Request limit reached. Try again shortly.")
            self.calls.append(now)


def evidence_key(files, text="", query=""):
    digest = hashlib.sha256()
    for name, data in [(query, text.encode()), *files]:
        digest.update(hashlib.sha256(name.encode()).digest())
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


class Runtime:
    def __init__(self, *, engine_factory=None, provider_factory=None):
        self.settings = Settings(
            _env_file=None, provider="disabled", document_pdf_pages=30, document_images=8,
            document_content_bytes=5 * 1024**2, document_docx_expanded_bytes=24 * 1024**2,
            document_timeout=75, storage_limit=32 * 1024**2, default_image_count=MAX_IMAGES,
            default_image_bytes=8 * 1024**2, enable_ocr=True,
            text_batch_size=8, image_batch_size=4,
        )
        self.pool = ModelPool(self.settings)
        self.engine = engine_factory or self.pool.engine
        self.provider_factory = provider_factory or self.provider
        self.workers = BoundedSemaphore(1)
        self.requests = RateWindow(20)
        self.access_attempts = RateWindow(30)
        self.public_gemini = PublicGeminiQuota()

    @staticmethod
    def provider(mode, model, key, url):
        if mode == "gemini" and key:
            from contextpilot.providers.gemini import GeminiProvider

            return GeminiProvider(model, key, timeout=40)
        if mode == "ollama" and urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1"}:
            return OllamaProvider(model, url, timeout=180)
        return None

    @contextmanager
    def staged(self, files):
        if len(files) > MAX_FILES or sum(len(content) for _, content in files) > MAX_BYTES:
            raise ApiError(413, "workspace_size", "Use at most eight files and 12 MiB of uploads per run.")
        with available_slot(self.workers, "Workspace"):
            self.requests.take()
            with TemporaryDirectory(prefix="contextpilot-streamlit-") as directory:
                root = Path(directory)
                store = UploadStore(root, self.settings)
                try:
                    uploads = [store.save(name, content) for name, content in files]
                    with store.borrow([upload.id for upload in uploads]) as items:
                        text_size = sum(len(item.text or "") + sum(
                            len(block["text"]) for block in (item.document or {}).get("texts", [])
                        ) for item in items)
                        tables = [table for item in items for table in (
                            [item.table] if item.table is not None else [entry["input"] for entry in (item.document or {}).get("tables", [])]
                        )]
                        image_count = sum(item.mime is not None for item in items) + sum(
                            len((item.document or {}).get("images", [])) for item in items
                        )
                        cells = sum(len(table.rows) * len(table.columns) for table in tables)
                        table_chars = sum(len(str(value)) for table in tables for row in table.rows
                                          for value in row if value is not None)
                        if text_size > MAX_TEXT or image_count > 16 or cells > 30_000 or table_chars > 192_000:
                            raise ApiError(413, "extracted_context_limit",
                                           "Use up to 64,000 text characters, 16 images, and 30,000 table cells totaling 192,000 characters.")
                    yield root, store, uploads
                finally:
                    for identifier in list(store.items):
                        store.delete(identifier)

    @staticmethod
    def preview(store, uploads):
        thumbnails = {}
        previews = []
        with store.borrow([upload.id for upload in uploads]) as items:
            for upload, item in zip(uploads, items, strict=True):
                public = upload.model_dump(mode="json", exclude={"content_url"})
                images = []
                if item.mime:
                    images.append({"id": str(upload.id), "path": item.path, "caption": upload.filename})
                if item.document:
                    images.extend(
                        {**asset, "path": Path(item.assets.name) / asset["asset"],
                         "caption": f"{upload.filename} · {source_label(asset['location'])}"}
                        for asset in item.document["images"]
                    )
                for image in images:
                    with Image.open(image["path"]) as source:
                        source.thumbnail((300, 200))
                        buffer = io.BytesIO()
                        source.convert("RGB").save(buffer, "JPEG", quality=76)
                    thumbnails[image["id"]] = (buffer.getvalue(), image["caption"])
                public["images"] = [image["id"] for image in images]
                previews.append(public)
        return previews, thumbnails

    def inspect(self, files):
        with self.staged(files) as (_, store, uploads):
            return self.preview(store, uploads)

    def run(self, files, query, text, options, captions, plans, *, action, mode="disabled", model="",
            key=None, url="http://127.0.0.1:11434", consent=False, output=256,
            public_gemini_session=None, progress=lambda _: None):
        if mode == "gemini" and action != "optimize" and not consent:
            raise ApiError(403, "consent_required", "Confirm external processing before sending evidence to Gemini.")
        if not query.strip() or len(query) > 4000 or len(text) > 24_000:
            raise ApiError(422, "query_limit", "Enter a query up to 4,000 characters and text up to 24,000 characters.")
        if not text.strip() and not files:
            raise ApiError(422, "context_required", "Paste text or upload evidence.")
        if not 1 <= output <= MAX_OUTPUT or not 1 <= (options.get("token_budget") or 512) <= MAX_TOKENS:
            raise ApiError(422, "budget_limit", "The requested token or output budget exceeds this workspace's limits.")
        if not 0 <= (options.get("max_images") if options.get("max_images") is not None else 4) <= MAX_IMAGES:
            raise ApiError(422, "budget_limit", "The requested image count exceeds this workspace's limit.")
        if options.get("max_image_bytes") is not None and not 0 <= options["max_image_bytes"] <= 8 * 1024**2:
            raise ApiError(422, "budget_limit", "The requested image bytes exceed this workspace's limit.")
        progress("Validating uploads and extracting evidence")
        with self.staged(files) as (root, store, uploads):
            table_queries = {}
            for (file_index, table_index), plan in plans.items():
                preview = uploads[file_index].preview
                table_id = preview["tables"][table_index]["table_id"] if "tables" in preview else preview["table_id"]
                table_queries[table_id] = plan
            use_provider = mode if action != "optimize" else "disabled"
            selected = model or "gemma3:4b"
            config = self.settings.model_copy(update={
                "provider": use_provider, "provider_models": [selected], "gemini_model": selected,
            })
            provider = self.provider_factory(use_provider, selected, key, url)
            if use_provider == "gemini" and public_gemini_session is not None:
                output = min(output, MAX_GENERATION_OUTPUT)
                config.model_window = min(config.model_window, MAX_GENERATION_WINDOW)
                if provider is not None:
                    provider = PublicGemini(provider, self.public_gemini, public_gemini_session,
                                            calls=2 if action == "compare" else 1)
            service = OptimizationService(config, store, root, engine_factory=self.engine,
                                          provider_factory=lambda _: provider, model_pool=self.pool)
            payload = OptimizeRequest(
                query=query, context=text, table_queries=table_queries, max_output_tokens=output,
                uploads=[UploadRef(id=upload.id, caption=captions.get(index, "")) for index, upload in enumerate(uploads)],
                options=Options.model_validate({**options, "text_compression": options.get("text_compression", "auto")}),
            )
            result = service.run(payload, mode=action, progress=progress)
            previews, thumbnails = self.preview(store, uploads)
            data = result if isinstance(result, dict) else result.model_dump(mode="json")
            optimized = data.get("optimized", data)
            for image in optimized["original_images"]:
                image.pop("content_url", None)
            for image in optimized["result"]["selected_images"]:
                image.pop("preview_url", None)
            return data, previews, thumbnails


def source_label(source):
    return " · ".join(str(part) for part in (
        source.get("filename"),
        f"Page {source['page']}" if source.get("page") else None,
        f"Block {source['block']}" if source.get("block") else None,
        f"Table {source['table']}" if source.get("table") else None,
        f"Image {source['image']}" if source.get("image") else None,
        "OCR" if source.get("method") == "ocr" else None,
    ) if part)


def csv_bytes(rows):
    if not rows:
        return b""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fields)
    writer.writeheader()
    for row in rows:
        # Protect spreadsheet consumers from interpreting uploaded text as formulas.
        writer.writerow({key: ("'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value)
                         for key, value in row.items()})
    return output.getvalue().encode("utf-8")


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
