import re
import time
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, RLock

import requests
from pydantic import ValidationError

from contextpilot.api.errors import ApiError
from contextpilot.api.schemas import OptimizationResponse
from contextpilot.api.uploads import table_preview
from contextpilot.core.adaptive import AdaptiveOptions, ModelCapabilities
from contextpilot.core.multimodal_pipeline import MultimodalContextPilot
from contextpilot.core.pipeline import ContextPilot
from contextpilot.encoders.image_encoder import ImageEncoder
from contextpilot.encoders.text_encoder import TextEncoder
from contextpilot.multimodal_schemas import ImageInput, MultimodalOptimizationRequest
from contextpilot.optimization.table_compressor import render_table, table_headers
from contextpilot.optimization.table_query import infer_query
from contextpilot.providers.base import LLMProvider
from contextpilot.providers.ollama_provider import OllamaProvider
from contextpilot.providers.openai_compatible import OpenAICompatibleProvider
from contextpilot.sdk import LocalClient


@contextmanager
def available_slot(semaphore, label):
    if not semaphore.acquire(blocking=False):
        raise ApiError(429, "capacity", f"{label} is busy. Try again shortly.")
    try:
        yield
    finally:
        semaphore.release()


class ModelPool:
    """Load each pretrained model once per process, and reuse it across requests."""

    def __init__(self, settings):
        self.settings = settings
        self.text = None
        self.image = None
        self.status = "ready"
        self.lock = RLock()

    def encode_batch(self, paths):
        with self.lock:
            if self.image is None:
                self.image = ImageEncoder(batch_size=self.settings.image_batch_size)
            encoder = self.image
        return encoder.encode_batch(paths)

    def engine(self, options, directory, profile, local_compressor):
        with self.lock:
            if self.text is None:
                self.status = "loading"
                try:
                    self.text = TextEncoder(model_name=self.settings.encoder_model, batch_size=self.settings.text_batch_size)
                except Exception:
                    self.status = "unavailable"
                    raise
                self.status = "loaded"
        return MultimodalContextPilot(
            text_engine=ContextPilot(relevance_threshold=options.text_threshold, encoder=self.text),
            image_encoder=self, output_dir=directory, enable_ocr=self.settings.enable_ocr,
            image_relevance_threshold=options.image_threshold, table_relevance_threshold=options.table_threshold,
            text_weight=options.text_weight, image_weight=options.image_weight, table_weight=options.table_weight,
            max_image_bytes=profile.max_image_bytes, model_profile=profile,
            adaptive_options=AdaptiveOptions(
                fusion=options.dynamic_fusion, text_compression=options.text_compression,
                local_compressor=local_compressor, image_max_edge=options.photo_max_edge,
                image_quality=options.photo_quality,
            ),
        )


def raw_context(request):
    blocks = [request.context] if request.context else []
    blocks.extend(
        f"Table {table.table_id} (CSV)\n{render_table(table_headers(table.columns), table.rows, 'csv')}"
        for table in request.tables
    )
    return "\n\n".join(blocks)


def text_trace(chunks, retained, actions, parts):
    def normalize(text):
        return re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))

    offset = 0
    spans = []
    strings = []
    for text, source in parts:
        text = normalize(text)
        strings.append(text)
        if source:
            spans.append((offset, offset + len(text), source))
        offset += len(text) + 2
    context = "\n\n".join(strings)
    boundaries = [end for _, end, _ in spans]
    cursor = 0
    for chunk in chunks:
        identifier = str(chunk.chunk_id)
        offset = context.find(chunk.text, cursor)
        sources = []
        if offset >= 0:
            cursor = offset + len(chunk.text)
            for index in range(bisect_right(boundaries, offset), len(spans)):
                start, _, source = spans[index]
                if start >= cursor:
                    break
                sources.append(source)
        yield {"id": identifier, "text": chunk.text, "retained": identifier in retained,
               **actions.get(identifier, {}), **({"sources": sources} if sources else {})}


class OptimizationService:
    def __init__(self, settings, uploads, root, engine_factory=None, provider_factory=None, *, model_pool=None):
        self.settings = settings
        self.uploads = uploads
        self.root = root
        self.models = model_pool or ModelPool(settings)
        self.engine_factory = engine_factory or self.models.engine
        self.provider_factory = provider_factory or self._provider
        self.inference = BoundedSemaphore(settings.inference_slots)
        self.generation = BoundedSemaphore(settings.generation_slots)

    def _provider(self, model) -> LLMProvider | None:
        config = self.settings
        if config.provider == "gemini" and config.provider_key:
            from contextpilot.providers.gemini import GeminiProvider

            return GeminiProvider(model, config.provider_key.get_secret_value(), min(config.provider_timeout, 40))
        if config.provider == "ollama":
            return OllamaProvider(model, config.provider_url, config.provider_timeout, config.model_window)
        if config.provider == "openai-compatible":
            return OpenAICompatibleProvider(
                config.provider_url, model,
                api_key=config.provider_key.get_secret_value() if config.provider_key else None,
                timeout=config.provider_timeout, vision=config.visual_provider,
            )
        return None

    def list_models(self):
        return [
            {"id": model, "provider": self.settings.provider, "available": self._available(self.provider_factory(model)),
             "vision": self.settings.visual_provider, "context_window": self.settings.model_window}
            for model in self.model_identifiers()
        ]

    def model_identifiers(self):
        if self.settings.provider == "gemini":
            return [self.settings.gemini_model]
        return [] if self.settings.provider in {"none", "disabled"} else self.settings.provider_models

    @staticmethod
    def _available(provider):
        try:
            return bool(provider and provider.is_available())
        except (requests.RequestException, ValueError, OSError):
            return False

    def _request(self, payload, items):
        text = [(payload.context, None)] if payload.context.strip() else []
        images = []
        image_details = []
        table_sources = {}
        warnings = []
        tables = [table.model_copy(update={"source": "inline"}) for table in payload.tables]
        for reference, item in zip(payload.uploads, items, strict=True):
            identifier = str(reference.id)
            if item.document is not None:
                document = item.document
                source = {"upload_id": identifier, "filename": item.public.filename}
                warnings.extend(f"{item.public.filename}: {warning}" for warning in document["warnings"])
                for block in document["texts"]:
                    text.append((block["text"], {**source, **block["location"]}))
                for table in document["tables"]:
                    tables.append(table["input"])
                    table_sources[table["input"].table_id] = {**source, **table["location"]}
                for asset in document["images"]:
                    location = {**source, **asset["location"]}
                    caption = f"{item.public.filename}: {asset['caption']}"
                    images.append(ImageInput(
                        image_id=asset["id"], path=Path(item.assets.name) / asset["asset"],
                        caption=caption, metadata={"kind": "document", "source": location},
                    ))
                    image_details.append({
                        "id": asset["id"], "filename": item.public.filename, "kind": "image",
                        "size": asset["bytes"], "content_url": asset["url"], "caption": caption, "source": location,
                    })
            elif item.text is not None:
                text.append((item.text, None))
            elif item.table is not None:
                tables.append(item.table.model_copy(update={"table_id": reference.table_id or item.table.table_id}))
            else:
                caption = reference.caption or Path(item.public.filename).stem.replace("_", " ")
                images.append(ImageInput(
                    image_id=identifier, path=item.path, caption=caption,
                    metadata={"kind": "photo", "text_free": True} if reference.text_free_photo else {},
                ))
                image_details.append({**item.public.model_dump(mode="json"), "caption": caption})

        context = "\n\n".join(content for content, _ in text)
        if len(context) > 250_000 or sum(len(table.rows) * len(table.columns) for table in tables) > 200_000:
            raise ApiError(422, "context_size", "The combined text or table context exceeds the application limit.")
        options = payload.options
        try:
            request = MultimodalOptimizationRequest(
                query=payload.query, context=context, images=images, tables=tables,
                table_queries=payload.table_queries, required_modalities=payload.required_modalities,
                required_sources=payload.required_sources, strategy=options.strategy or self.settings.default_strategy,
                token_budget=options.token_budget or self.settings.default_token_budget,
                max_images=options.max_images if options.max_images is not None else self.settings.default_image_count,
                max_image_bytes=options.max_image_bytes if options.max_image_bytes is not None else self.settings.default_image_bytes,
            )
        except ValidationError as error:
            raise ApiError(422, "context_validation", "Use unique image and table IDs and valid table query references.") from error
        return request, image_details, text, table_sources, warnings

    def _generation(self, provider, request, *, result=None, raw=None, output_tokens=256):
        if not self._available(provider):
            return {"error": {"code": "provider_unavailable", "message": "The configured model is unavailable. Optimization is still available."}}
        image_paths = [image.path for image in (result.selected_images if result else request.images)]
        if image_paths and not self.settings.visual_provider:
            return {"error": {"code": "vision_unsupported", "message": "The configured provider does not accept images."}}
        try:
            with available_slot(self.generation, "Generation"):
                if result is not None:
                    return provider.generate_optimized(request.query, result, output_tokens)
                return provider.generate(request.query, raw, image_paths, output_tokens)
        except ApiError as error:
            return {"error": error.as_dict()}
        except requests.Timeout:
            return {"error": {"code": "provider_timeout", "message": "The configured model timed out."}}
        except (requests.RequestException, ValueError, OSError, KeyError, IndexError, TypeError):
            return {"error": {"code": "provider_error", "message": "The configured model could not complete generation."}}

    def run(self, payload, *, mode="optimize", progress=lambda stage: None):
        start = time.perf_counter()
        options = payload.options
        models = self.model_identifiers()
        selected_model = payload.model or (models[0] if models else None)
        if payload.model is not None and payload.model not in models:
            raise ApiError(422, "unknown_model", "Select a model configured by the server.")
        provider = self.provider_factory(selected_model) if selected_model is not None and mode != "optimize" else None
        output_tokens = min(payload.max_output_tokens, self.settings.model_window // 2)
        if self.settings.public_mode:
            if (len(payload.context) > 24_000 or len(payload.uploads) > 8 or
                payload.max_output_tokens > 512 or (options.token_budget or 0) > 4096 or
                (options.max_images or 0) > 4 or (options.max_image_bytes or 0) > 10 * 1024**2):
                raise ApiError(422, "demo_limits", "Use up to eight uploads, 24,000 text characters, four images, 4,096 context tokens and 512 output tokens.")
        with self.uploads.borrow([ref.id for ref in payload.uploads]) as items:
            if self.settings.public_mode and sum(item.public.size for item in items) > 12 * 1024**2:
                raise ApiError(413, "demo_limits", "Use up to 12 MiB of uploads per request.")
            request, original_images, text_parts, table_sources, warnings = self._request(payload, items)
            if self.settings.public_mode and (len(request.context) > 64_000 or len(request.images) > 12 or
                sum(len(table.rows) * len(table.columns) for table in request.tables) > 30_000 or
                sum(len(str(cell)) for table in request.tables for row in table.rows for cell in row if cell is not None) > 192_000):
                raise ApiError(422, "extracted_context_limit", "The extracted evidence exceeds the demo limits. Use smaller inputs.")
            profile = ModelCapabilities(
                context_window=self.settings.model_window, reserved_output_tokens=output_tokens,
                visual_tokens_per_image=self.settings.vision_tokens,
                max_images=self.settings.default_image_count, max_image_bytes=self.settings.default_image_bytes,
            )
            callback = None
            if options.text_compression == "local":
                if mode != "optimize" and self.settings.provider != "gemini" and self._available(provider):
                    def callback(query, text):
                        try:
                            with available_slot(self.generation, "Generation"):
                                return provider.compress_extractively(query, text)
                        except (ApiError, requests.RequestException, ValueError, KeyError, IndexError) as error:
                            raise RuntimeError("Local sentence extraction unavailable") from error
                else:
                    warnings.append("Local extraction is available in generation workflows with an online model.")
            progress("Optimizing evidence")
            with TemporaryDirectory(dir=self.root, prefix="inference-") as directory:
                with available_slot(self.inference, "Optimization"):
                    engine = self.engine_factory(options, directory, profile, callback)
                    try:
                        result, trace = LocalClient(engine=engine).optimize(request)
                    except (ValueError, KeyError) as error:
                        raise ApiError(422, "optimization_input", "Check table columns, filters, and modality settings.") from error
                    chunks = engine.text_engine.segmenter.segment(
                        request.context, strategy=engine.text_engine.segmentation_strategy,
                    )
                raw = raw_context(request)
                raw_tokens = engine.counter.count(raw)
                usage = None
                baseline = None
                if mode == "compare":
                    progress("Generating baseline answer")
                    baseline_estimate = (
                        raw_tokens * profile.text_token_multiplier + len(request.images) * profile.visual_tokens_per_image
                        + profile.prompt_overhead_tokens + output_tokens + engine.counter.count(request.query)
                    )
                    if baseline_estimate <= profile.context_window:
                        baseline_usage = self._generation(provider, request, raw=raw, output_tokens=output_tokens)
                    else:
                        baseline_usage = {"error": {"code": "baseline_window", "message": "Raw context exceeds the estimated model window."}}
                    baseline = {
                        "context_tokens": raw_tokens, "images": len(request.images),
                        "image_bytes": result.original_image_bytes, "generation": baseline_usage,
                    }
                if mode in {"generate", "compare"}:
                    progress("Generating optimized answer")
                    usage = self._generation(provider, request, result=result, output_tokens=output_tokens)
                retained = set(trace.get("retained_text_chunk_ids", []))
                warnings.extend(trace.get("evidence_validation", {}).get("missing", []))
                warnings.extend(
                    f"Table {identifier} has unresolved aggregation."
                    for identifier, detail in trace.get("tables", {}).items()
                    if detail.get("aggregation") == "unresolved"
                )
                for table in request.tables:
                    details = trace.get("tables", {}).get(table.table_id)
                    if details is not None and table.table_id in table_sources:
                        details["source"] = table_sources[table.table_id]
                    if details is not None and details.get("aggregation") != "unresolved":
                        plan = request.table_queries.get(table.table_id)
                        if plan is None:
                            plan, _ = infer_query(request.query, table)
                        if plan and plan.filters:
                            details["filters"] = [entry.model_dump(mode="json") for entry in plan.filters]
                data = result.model_dump(mode="json", exclude={"selected_images"})
                image_sources = {image["id"]: image for image in original_images}
                data["selected_images"] = [
                    {**image.model_dump(mode="json", exclude={"path", "source_path", "metadata"}),
                     "preview_url": image_sources[image.image_id]["content_url"],
                     "source": image_sources[image.image_id].get("source")}
                    for image in result.selected_images
                ]
                metrics = {
                    "original_context_tokens": raw_tokens, "optimized_context_tokens": result.estimated_context_tokens,
                    "context_reduction_percent": (100 * (raw_tokens - result.estimated_context_tokens) / raw_tokens
                                                  if raw_tokens else None),
                    "estimated_model_prompt_tokens": result.model_budget.get("estimated_prompt_tokens"),
                    "optimization_ms": result.latency_ms,
                    "end_to_end_ms": (time.perf_counter() - start) * 1000,
                    "budget_compliant": all(trace.get(key, True) for key in (
                        "text_budget_satisfied", "image_budget_satisfied", "byte_budget_satisfied", "model_budget_satisfied",
                    )),
                }
                response = OptimizationResponse(
                    strategy=trace.get("strategy", request.strategy), original_context=raw,
                    original_images=original_images, original_tables=[
                        {**table_preview(table), **({"source": table_sources[table.table_id]}
                                                    if table.table_id in table_sources else {})}
                        for table in request.tables
                    ],
                    text_chunks=list(text_trace(chunks, retained, trace.get("text_actions", {}), text_parts)),
                    result=data, trace=trace, warnings=warnings, metrics=metrics, generation=usage,
                )
                if baseline is not None:
                    return {"baseline": baseline, "optimized": response.model_dump(mode="json")}
                return response
