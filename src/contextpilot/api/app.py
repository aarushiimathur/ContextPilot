import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import Headers, MutableHeaders

from contextpilot.api.config import Settings
from contextpilot.api.errors import ApiError
from contextpilot.api.jobs import Jobs
from contextpilot.api.public import PublicLimits, allow_generation, owner, workspace_owner
from contextpilot.api.schemas import JobResponse, OptimizationResponse, OptimizeRequest, UploadResult
from contextpilot.api.service import OptimizationService, available_slot
from contextpilot.api.uploads import UploadStore


log = logging.getLogger("contextpilot.api")
BENCHMARKS = {
    "adaptive_fast": ("Adaptive evaluation", "fast"),
    "adaptive_smoke": ("Adaptive local smoke", "live"),
    "structured": ("Structured-data evaluation", "live"),
}


class RequestPolicy:
    def __init__(self, app, settings):
        self.app = app
        self.settings = settings
        self.limits = PublicLimits(settings)
        self.active_writes = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        identifier = uuid4().hex
        scope.setdefault("state", {})["request_id"] = identifier
        headers = Headers(scope=scope)
        method = scope["method"]
        status_code = 500
        response_started = False
        workspace = None
        writing = False

        async def send_headers(message):
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_started = True
                outgoing = MutableHeaders(scope=message)
                outgoing["x-request-id"] = identifier
                outgoing["x-content-type-options"] = "nosniff"
                if scope["path"].startswith("/api/"):
                    outgoing["cache-control"] = "no-store"
            await send(message)

        async def reject(status, code, message):
            response = JSONResponse({"error": {"code": code, "message": message}, "request_id": identifier}, status,
                                    headers={"Retry-After": "60"} if status == 429 else None)
            await response(scope, receive, send_headers)

        try:
            path = scope["path"].removeprefix("/api/v1")
            private = scope["path"].startswith("/api/v1/") and (
                path not in {"/config", "/models", "/benchmarks"} and not path.startswith("/benchmarks/")
            )
            if self.settings.public_mode and private and method != "OPTIONS":
                identity = workspace_owner(headers)
                workspace = owner.set(identity)
                if method != "GET":
                    self.limits.take((scope.get("client") or ("unknown",))[0], identity)
            if method in {"POST", "PUT", "PATCH", "DELETE"}:
                origin = headers.get("origin")
                current_origin = f"{scope['scheme']}://{headers.get('host', '')}"
                if origin and origin not in self.settings.cors_origins and origin != current_origin:
                    await reject(403, "origin", "This origin is not allowed.")
                    return
            if method in {"POST", "PUT", "PATCH"}:
                if self.settings.public_mode:
                    if self.active_writes >= 3:
                        raise ApiError(429, "capacity", "The demo is busy. Try again shortly.")
                    self.active_writes += 1
                    writing = True
                try:
                    size = int(headers.get("content-length", "0"))
                except ValueError:
                    await reject(400, "content_length", "Invalid Content-Length.")
                    return
                if size < 0 or size > self.settings.body_limit:
                    await reject(413, "request_too_large", "The request exceeds the body limit.")
                    return
                body = bytearray()
                deadline = asyncio.get_running_loop().time() + 15 if self.settings.public_mode else None
                while True:
                    async with asyncio.timeout_at(deadline):
                        message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > self.settings.body_limit:
                        await reject(413, "request_too_large", "The request exceeds the body limit.")
                        return
                    body.extend(chunk)
                    if not message.get("more_body"):
                        break

                sent = False

                async def replay():
                    nonlocal sent
                    if sent:
                        return await receive()
                    sent = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}

                async with asyncio.timeout(self.settings.request_timeout if self.settings.public_mode else None):
                    await self.app(scope, replay, send_headers)
            else:
                await self.app(scope, receive, send_headers)
        except ApiError as error:
            await reject(error.status, error.code, error.message)
        except TimeoutError:
            if response_started:
                raise
            await reject(504, "request_timeout", "The request timed out. Try fewer files or a smaller context.")
        except Exception as error:
            if response_started:
                raise
            log.error(json.dumps({"event": "internal_error", "request_id": identifier,
                                  "error_type": type(error).__name__}))
            await reject(500, "internal_error", "ContextPilot could not complete the request.")
        finally:
            if writing:
                self.active_writes -= 1
            if workspace is not None:
                owner.reset(workspace)
            route = scope.get("route")
            log.info(json.dumps({
                "event": "request", "request_id": identifier, "method": method,
                "route": getattr(route, "path", "unmatched"), "status": status_code,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            }))


def get_service(request: Request):
    return request.app.state.service


Service = Annotated[OptimizationService, Depends(get_service)]
router = APIRouter(prefix="/api/v1")


@router.get("/models", tags=["Configuration"])
def models(service: Service):
    return service.list_models()


@router.get("/config", tags=["Configuration"])
def config(service: Service):
    settings = service.settings
    return {
        "default_strategy": settings.default_strategy, "default_token_budget": settings.default_token_budget,
        "default_image_count": settings.default_image_count, "default_image_bytes": settings.default_image_bytes,
        "upload_limit": settings.upload_limit, "upload_ttl_seconds": settings.upload_ttl,
        "model_window": settings.model_window, "estimated_visual_tokens": settings.vision_tokens,
        "provider": settings.provider, "enable_ocr": settings.enable_ocr,
        "public_mode": settings.public_mode, "external_consent_required": settings.provider == "gemini",
        "generation_access_code": settings.public_mode and settings.provider == "gemini",
        "input_formats": ["txt", "md", "png", "jpg", "jpeg", "webp", "csv", "xlsx", "json", "pdf", "docx"],
        "document_file_limit": settings.document_file_limit,
        "document_pdf_pages": settings.document_pdf_pages,
        "document_images": settings.document_images,
        "document_content_bytes": settings.document_content_bytes,
        "document_timeout": settings.document_timeout,
        "document_docx_expanded_bytes": settings.document_docx_expanded_bytes,
        "document_ocr": settings.document_ocr,
    }


@router.post("/upload", tags=["Uploads"], response_model=UploadResult, status_code=201)
def upload(file: Annotated[UploadFile, File()], service: Service):
    try:
        if service.settings.public_mode:
            with available_slot(service.uploads.ingestion_slot, "Upload processing"):
                return save_upload(file, service)
        return save_upload(file, service)
    finally:
        file.file.close()


def save_upload(file, service):
    data = file.file.read(max(service.settings.upload_limit, service.settings.document_file_limit) + 1)
    return service.uploads.save(file.filename or "", data)


@router.get("/uploads/{id}/content", tags=["Uploads"])
def image_preview(id: UUID, service: Service):
    with service.uploads.borrow([id]) as items:
        item = items[0]
        if item.mime is None:
            raise ApiError(404, "preview_not_found", "This file has no image preview.")
        return Response(item.path.read_bytes(), media_type=item.mime,
                        headers={"content-security-policy": "default-src 'none'; sandbox"})


@router.delete("/uploads/{id}", tags=["Uploads"], status_code=204)
def delete_upload(id: UUID, service: Service):
    service.uploads.delete(id)
    return Response(status_code=204)


@router.get("/uploads/{id}/images/{index}", tags=["Uploads"])
def document_image_preview(id: UUID, index: int, service: Service):
    with service.uploads.borrow([id]) as items:
        item = items[0]
        if not item.document or not 1 <= index <= len(item.document["images"]):
            raise ApiError(404, "preview_not_found", "This document image is unavailable.")
        path = Path(item.assets.name) / item.document["images"][index - 1]["asset"]
        return Response(path.read_bytes(), media_type="image/png",
                        headers={"content-security-policy": "default-src 'none'; sandbox"})


@router.post("/optimize", tags=["Optimization"], response_model=OptimizationResponse)
def optimize(payload: OptimizeRequest, service: Service):
    return service.run(payload)


@router.post("/generate", tags=["Optimization"], response_model=OptimizationResponse)
def generate(payload: OptimizeRequest, request: Request, service: Service):
    allow_generation(service.settings, request, payload)
    return service.run(payload, mode="generate")


@router.post("/compare", tags=["Optimization"], response_model=JobResponse, status_code=202)
def compare(payload: OptimizeRequest, request: Request, service: Service):
    allow_generation(service.settings, request, payload)
    with service.uploads.borrow([ref.id for ref in payload.uploads]):
        pass
    return request.app.state.jobs.submit(lambda progress: service.run(payload, mode="compare", progress=progress))


@router.get("/jobs/{id}", tags=["Jobs"], response_model=JobResponse)
def get_job(id: UUID, request: Request):
    return request.app.state.jobs.get(id)


@router.delete("/jobs/{id}", tags=["Jobs"], response_model=JobResponse)
def cancel_job(id: UUID, request: Request):
    return request.app.state.jobs.cancel(id)


@router.get("/benchmarks", tags=["Benchmarks"])
def benchmarks(service: Service):
    return [
        {"id": identifier, "label": label, "mode": mode, "synthetic": True,
         "formats": [kind for kind in ("json", "csv") if (service.settings.benchmark_dir / f"{identifier}.{kind}").is_file()]}
        for identifier, (label, mode) in BENCHMARKS.items()
        if (service.settings.benchmark_dir / f"{identifier}.json").is_file()
    ]


@router.get("/benchmarks/{id}", tags=["Benchmarks"])
def benchmark(id: str, service: Service, format: str = "json"):
    if id not in BENCHMARKS or format not in {"json", "csv"}:
        raise ApiError(404, "benchmark_not_found", "This benchmark or export format is unavailable.")
    path = service.settings.benchmark_dir / f"{id}.{format}"
    if not path.is_file():
        raise ApiError(404, "benchmark_not_found", "This benchmark or export format is unavailable.")
    return FileResponse(path, media_type="text/csv" if format == "csv" else "application/json",
                        filename=path.name if format == "csv" else None)


def create_app(settings=None, *, engine_factory=None, provider_factory=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application):
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="session-", dir=settings.storage_dir) as directory:
            root = Path(directory)
            uploads = UploadStore(root, settings)
            jobs = Jobs(settings)
            application.state.service = OptimizationService(settings, uploads, root, engine_factory, provider_factory)
            application.state.jobs = jobs

            async def sweep():
                while True:
                    await asyncio.sleep(20)
                    try:
                        await asyncio.to_thread(uploads.cleanup)
                        await asyncio.to_thread(jobs.cleanup)
                    except OSError as error:
                        log.warning("cleanup_failed error_type=%s", type(error).__name__)

            cleanup = asyncio.create_task(sweep())
            try:
                yield
            finally:
                cleanup.cancel()
                with suppress(asyncio.CancelledError):
                    await cleanup
                await asyncio.to_thread(jobs.close)

    application = FastAPI(
        title="ContextPilot", version="1.0.0", lifespan=lifespan,
        description="Text, image, and table optimization with optional language model generation.",
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    application.add_middleware(RequestPolicy, settings=settings)
    application.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-ContextPilot-Session", "X-ContextPilot-Demo-Code"],
        expose_headers=["X-Request-ID", "Retry-After"], allow_credentials=False,
    )

    def error_response(request, error, fields=None):
        identifier = getattr(request.state, "request_id", uuid4().hex)
        body = {"error": error.as_dict(), "request_id": identifier}
        if fields:
            body["error"]["fields"] = fields
        return JSONResponse(body, error.status, headers={"x-request-id": identifier, "cache-control": "no-store"})

    @application.exception_handler(ApiError)
    async def api_error(request, error):
        return error_response(request, error)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        fields = [{"field": ".".join(map(str, item["loc"])), "message": item["msg"]} for item in error.errors()[:12]]
        return error_response(request, ApiError(422, "validation", "Check the highlighted request fields."), fields)

    @application.exception_handler(Exception)
    async def internal_error(request, error):
        log.error("internal_error request_id=%s error_type=%s",
                  getattr(request.state, "request_id", ""), type(error).__name__)
        return error_response(request, ApiError(500, "internal_error", "ContextPilot could not complete the request."))

    @application.get("/health", tags=["Configuration"])
    def health(service: Service):
        loaded = service.models.text is not None
        return {"status": "ok", "engine": "loaded" if loaded else service.models.status, "provider": service.settings.provider}

    @application.get("/ready", tags=["Configuration"])
    def readiness(service: Service):
        return {"status": "ready", "text_model": service.models.status,
                "image_model": "loaded" if service.models.image is not None else "lazy"}

    application.include_router(router)
    return application


app = create_app()
