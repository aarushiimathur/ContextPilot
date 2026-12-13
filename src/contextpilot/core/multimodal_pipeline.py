import time
from dataclasses import asdict
from math import ceil

from contextpilot.core.adaptive import (
    AdaptiveOptions, AdaptivePass, ModelCapabilities, analyze_query, modality_weights, select_strategy,
)
from contextpilot.core.pipeline import ContextPilot
from contextpilot.optimization.evidence import compress_text, facts, safe_deduplicate, validate_evidence

from contextpilot.multimodal_schemas import (
    MultimodalOptimizationResult,
    OptimizedImage
)

from contextpilot.encoders.image_encoder import ImageEncoder

from contextpilot.preprocessing.ocr import OCRExtractor

from contextpilot.scoring.image_relevance import (
    ImageRelevanceScorer
)

from contextpilot.optimization.image_exact_dedup import (
    ExactImageDeduplicator
)

from contextpilot.optimization.image_semantic_dedup import (
    SemanticImageDeduplicator
)

from contextpilot.optimization.image_compressor import (
    ImageCompressor
)

from contextpilot.fusion.late_fusion import LateFusion
from contextpilot.optimization.table_compressor import join_context, render_table, table_headers
from contextpilot.scoring.table_relevance import TableRelevanceScorer

from contextpilot.tokenization.multimodal_budget import (
    MultimodalBudgetManager
)


class MultimodalContextPilot:

    def __init__(
        self,
        text_engine=None,
        image_encoder=None,
        image_relevance_threshold=0.35,
        image_similarity_threshold=0.95,
        text_weight=0.5,
        image_weight=0.5,
        max_image_bytes=10 * 1024 * 1024,
        output_dir="data/optimized_images",
        enable_ocr=True,
        table_weight=0.5,
        table_relevance_threshold=0.35,
        adaptive_options=None,
        model_profile=None,
    ):

        self.text_engine = (
            text_engine
            if text_engine is not None
            else ContextPilot()
        )

        self.counter = self.text_engine.counter

        self._image_encoder = image_encoder

        self.ocr = (
            OCRExtractor()
            if enable_ocr
            else None
        )

        self.image_scorer = ImageRelevanceScorer(
            text_encoder=self.text_engine.encoder,
            ocr=self.ocr,
            threshold=image_relevance_threshold
        )

        self.exact_image_dedup = ExactImageDeduplicator()

        self.semantic_image_dedup = SemanticImageDeduplicator(
            threshold=image_similarity_threshold
        )

        self.image_compressor = ImageCompressor(
            output_dir=output_dir
        )

        self.fusion = LateFusion(
            text_weight=text_weight,
            image_weight=image_weight,
            table_weight=table_weight
        )

        self.table_scorer = TableRelevanceScorer(
            self.text_engine.encoder, threshold=table_relevance_threshold
        )
        self.budget_manager = MultimodalBudgetManager(
            counter=self.counter
        )

        self.max_image_bytes = max_image_bytes
        self.adaptive_options = adaptive_options or AdaptiveOptions()
        self.model_profile = model_profile or ModelCapabilities()

    @property
    def image_encoder(self):
        if self._image_encoder is None:
            self._image_encoder = ImageEncoder()
        return self._image_encoder

    @image_encoder.setter
    def image_encoder(self, encoder):
        self._image_encoder = encoder

    def optimize_text(self, query, context, *, adaptive=None):

        if not context.strip():
            return [], {}

        engine = self.text_engine

        chunks = engine.segmenter.segment(
            context,
            strategy=engine.segmentation_strategy
        )

        if not chunks:
            return [], {}

        query_embedding = engine.encoder.encode(query)

        embeddings = engine.encoder.encode_batch(
            [chunk.text for chunk in chunks]
        )

        embeddings_by_id = {
            chunk.chunk_id: embedding
            for chunk, embedding in zip(
                chunks,
                embeddings
            )
        }

        scored = engine.scorer.score(
            query_embedding,
            embeddings,
            chunks
        )

        if adaptive:
            return self._adaptive_text(query, scored, adaptive)

        relevant = engine.scorer.filter(
            engine.scorer.rank(scored)
        )

        exact_unique = engine.exact_deduplicator.deduplicate(
            relevant
        )

        semantic_unique = engine.semantic_deduplicator.deduplicate(
            exact_unique,
            embeddings_by_id
        )

        compressed = engine.compressor.compress(
            semantic_unique
        )

        trace = {
            "original_text_chunks": len(chunks),
            "relevant_text_chunks": len(relevant),
            "exact_unique_text_chunks": len(exact_unique),
            "semantic_unique_text_chunks": len(semantic_unique),
            "compressed_text_chunks": len(compressed)
        }

        return compressed, trace

    def _adaptive_text(self, query, scored, adaptive):
        engine = self.text_engine
        required = adaptive.required("text")
        ranked = engine.scorer.rank(scored)
        threshold = adaptive.threshold([item.relevance_score for item in ranked], engine.scorer.threshold, "text")
        protected = set(required)
        if adaptive.analysis.numerical and adaptive.strategy == "conservative":
            terms = set(query.casefold().split())
            protected.update(str(item.chunk.chunk_id) for item in ranked
                             if any(char.isdigit() for char in item.chunk.text)
                             and len(terms.intersection(item.chunk.text.casefold().split())) >= 2)
        relevant = [item for item in ranked
                    if item.relevance_score >= threshold or str(item.chunk.chunk_id) in protected]
        unique = safe_deduplicate(relevant, protected) if adaptive.options.deduplication else relevant
        method = adaptive.compression_method()
        compressed = (
            compress_text(unique, query, engine, method, adaptive.options.local_compressor, protected)
            if adaptive.options.compression else unique
        )
        trace = {
            "original_text_chunks": len(scored), "relevant_text_chunks": len(relevant),
            "exact_unique_text_chunks": len(unique), "semantic_unique_text_chunks": len(unique),
            "compressed_text_chunks": len(compressed), "text_threshold": threshold,
            "protected_text_ids": sorted(protected), "text_actions": {},
        }
        after = {item.chunk.chunk_id: item.chunk.text for item in compressed}
        relevant_ids = {item.chunk.chunk_id for item in relevant}
        trace["text_actions"] = {
            str(item.chunk.chunk_id): {
                "action": (
                    "below threshold" if item.chunk.chunk_id not in relevant_ids
                    else "duplicate wording" if item.chunk.chunk_id not in after
                    else method if after[item.chunk.chunk_id] != item.chunk.text else "unchanged"
                ),
                "score": item.relevance_score,
            } for item in scored
        }
        trace["changed_numeric_text"] = [
            str(item.chunk.chunk_id) for item in scored if item.chunk.chunk_id in after
            and set(facts(item.chunk.text)) - set(facts(after[item.chunk.chunk_id]))
        ]
        return compressed, trace

    def optimize_images(self, query, images, *, adaptive=None):

        if not images:
            return [], {}, {}

        # Validate all images before processing.

        for image in images:
            self.image_compressor.processor.load_image(
                image.path
            )

        scored = self.image_scorer.score(
            query,
            images
        )

        if adaptive:
            required = adaptive.required("image")
            threshold = adaptive.threshold([item.relevance_score for item in scored],
                                           self.image_scorer.threshold, "image")
            relevant = [item for item in scored if item.relevance_score is None
                        or item.relevance_score >= threshold or item.image.image_id in required]
            protected = [item for item in relevant if item.image.image_id in required]
            exact_unique = (
                self.exact_image_dedup.deduplicate(relevant) if adaptive.options.deduplication else relevant
            )
            exact_ids = {item.image.image_id for item in exact_unique}
            semantic_unique = [*exact_unique, *(item for item in protected if item.image.image_id not in exact_ids)]
            if adaptive.options.deduplication and adaptive.strategy != "conservative" and not adaptive.analysis.numerical:
                groups = {}
                for item in semantic_unique:
                    source_id = item.image.metadata.get("source_id")
                    if (isinstance(source_id, str) and source_id
                            and item.image.image_id not in required
                            and self.semantic_image_dedup.factual_signature(item.image) is not None):
                        groups.setdefault(source_id, []).append(item)
                removed = set()
                for group in groups.values():
                    if len(group) < 2:
                        continue
                    embeddings = self.image_encoder.encode_batch([item.image.path for item in group])
                    for item, embedding in zip(group, embeddings, strict=True):
                        item.embedding = embedding
                    keep_ids = {item.image.image_id for item in self.semantic_image_dedup.deduplicate(group)}
                    removed.update(item.image.image_id for item in group if item.image.image_id not in keep_ids)
                semantic_unique = [item for item in semantic_unique if item.image.image_id not in removed]
        else:
            relevant = self.image_scorer.filter(scored)
            exact_unique = self.exact_image_dedup.deduplicate(relevant)

        # Generate visual embeddings only after exact
        # deduplication to avoid unnecessary inference.

        if exact_unique and not adaptive:

            embeddings = self.image_encoder.encode_batch(
                [
                    item.image.path
                    for item in exact_unique
                ]
            )

            for item, embedding in zip(
                exact_unique,
                embeddings
            ):

                item.embedding = embedding

        if not adaptive:
            semantic_unique = self.semantic_image_dedup.deduplicate(exact_unique)

        compressed_images = {}

        for item in semantic_unique:

            if not adaptive:
                info = self.image_compressor.compress(item.image.path)
            elif adaptive.options.compression:
                info = self.image_compressor.compress_adaptive(
                    item.image, max_edge=adaptive.options.image_max_edge,
                    quality=adaptive.options.image_quality, ocr=self.ocr,
                    protect=adaptive.strategy == "conservative" or adaptive.analysis.numerical
                    or "visual" in adaptive.analysis.intents or item.image.image_id in required,
                )
            else:
                size = item.image.path.stat().st_size
                info = {"path": item.image.path, "original_size_bytes": size,
                        "optimized_size_bytes": size, "method": "disabled"}
            compressed_images[item.image.image_id] = info

        trace = {
            "original_images": len(images),
            "relevant_images": len(relevant),
            "exact_unique_images": len(exact_unique),
            "semantic_unique_images": len(semantic_unique),

            "image_relevance_scores": [
                {
                    "image_id": item.image.image_id,
                    "score": item.relevance_score
                }
                for item in scored
            ]
        }
        if adaptive:
            trace["image_threshold"] = threshold
            relevant_ids = {item.image.image_id for item in relevant}
            trace["image_actions"] = {
                item.image.image_id: (
                    {key: value for key, value in compressed_images[item.image.image_id].items() if key != "path"}
                    if item.image.image_id in compressed_images else
                    {"method": "verified duplicate" if item.image.image_id in relevant_ids else "below threshold"}
                ) for item in scored
            }

        return semantic_unique, compressed_images, trace

    def optimize(self, request):

        result, _ = self.optimize_with_trace(request)

        return result

    def optimize_with_trace(self, request):
        if request.strategy == "fixed":
            result, trace = self._optimize(request)
            trace["strategy"] = "fixed"
            return result, trace
        start = time.perf_counter()
        analysis = analyze_query(request)
        table_tokens = sum(self.counter.count(render_table(table_headers(table.columns), table.rows, "csv"))
                           for table in request.tables)
        size = self.counter.count(request.context) + table_tokens
        size += len(request.images) * self.model_profile.visual_tokens_per_image
        pressure = size / request.token_budget
        strategy, reasons = select_strategy(request.strategy, analysis, size, request.token_budget)
        effective = AdaptivePass(strategy, analysis, self.adaptive_options, request, pressure)
        result, trace = self._optimize(request, effective)
        evidence = validate_evidence(request, analysis, result, trace)
        initial_evidence = evidence
        fallback_attempted = not evidence["passed"] and strategy != "conservative"
        fallback_used = False
        if fallback_attempted:
            fallback = AdaptivePass("conservative", analysis, self.adaptive_options, request, pressure)
            alternative, alternative_trace = self._optimize(request, fallback)
            alternative_evidence = validate_evidence(request, analysis, alternative, alternative_trace)
            if len(alternative_evidence["missing"]) <= len(evidence["missing"]):
                result, trace, evidence = alternative, alternative_trace, alternative_evidence
                strategy = "conservative"
                fallback_used = True
        trace.update(
            strategy=strategy, decision_reasons=reasons, query_analysis=asdict(analysis),
            budget_pressure=pressure, evidence_validation=evidence,
            fallback_attempted=fallback_attempted, fallback_used=fallback_used,
        )
        if fallback_attempted:
            trace["fallback_reasons"] = initial_evidence["missing"]
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result, trace

    def _optimize(self, request, adaptive=None):

        start = time.perf_counter()

        original_tokens = self.counter.count(
            request.context
        )

        original_image_bytes = sum(
            image.path.stat().st_size
            for image in request.images
        )

        adaptive_kwargs = {"adaptive": adaptive} if adaptive else {}
        text_chunks, text_trace = self.optimize_text(
            request.query,
            request.context,
            **adaptive_kwargs,
        )

        images, compressed_images, image_trace = (
            self.optimize_images(
                request.query,
                request.images,
                **adaptive_kwargs,
            )
        )

        tables = []
        table_trace = {}
        original_table_tokens = 0
        for table in request.tables:
            candidate, details = self.table_scorer.prepare(
                request.query, table, request.table_queries.get(table.table_id), **adaptive_kwargs,
            )
            if adaptive and not adaptive.options.compression:
                candidate.formats = ("csv",)
            tables.append(candidate)
            table_trace[table.table_id] = details
            original_table_tokens += self.counter.count(
                render_table(table_headers(table.columns), table.rows, "csv")
            )

        fusion = self.fusion
        if adaptive and adaptive.options.fusion:
            weights = modality_weights(adaptive.analysis)
            fusion = LateFusion(weights["text"], weights["image"], weights["table"])
        fusion_options = {"calibrate": True} if adaptive and adaptive.options.fusion else {}
        fused = fusion.fuse(text_chunks, images, tables, **fusion_options)
        byte_budget = self.max_image_bytes
        if request.max_image_bytes is not None:
            byte_budget = min(byte_budget, request.max_image_bytes)

        max_images = request.max_images
        model = self.model_profile if adaptive and adaptive.options.budgeting else None
        model_tokens = None
        priority = None
        query_tokens = 0
        if model:
            max_images = min(max_images, model.max_images)
            byte_budget = min(byte_budget, model.max_image_bytes)
            query_tokens = ceil(self.counter.count(request.query) * model.text_token_multiplier)
            model_tokens = model.context_window - model.reserved_output_tokens - model.prompt_overhead_tokens - query_tokens
            representatives = {}
            for item in fused:
                if item.modality in adaptive.analysis.required:
                    representatives.setdefault(item.modality, item.item_id)

            def priority(item):
                explicit = item.item_id in adaptive.required(item.modality)
                representative = representatives.get(item.modality) == item.item_id
                atomic = item.modality == "table" and item.payload.aggregated
                return explicit, representative, atomic, representative and item.modality != "table", item.fusion_score

        packed = self.budget_manager.pack(
            fused_items=fused,
            token_budget=request.token_budget,
            max_images=max_images,
            max_image_bytes=byte_budget,
            compressed_images=compressed_images,
            model_tokens=model_tokens,
            visual_tokens=model.visual_tokens_per_image if model else 0,
            text_multiplier=model.text_token_multiplier if model else 1,
            table_multiplier=model.table_token_multiplier if model else 1,
            priority=priority,
        )

        optimized_context = packed["optimized_context"]

        optimized_tokens = self.counter.count(
            optimized_context
        )

        selected_images = []

        for item in packed["image_items"]:

            scored_image = item.payload

            image = scored_image.image

            compressed = compressed_images[
                image.image_id
            ]

            selected_images.append(
                OptimizedImage(
                    image_id=image.image_id,
                    path=compressed["path"],
                    source_path=image.path,
                    metadata=image.metadata,
                    caption=image.caption,
                    extracted_text=image.extracted_text,
                    relevance_score=scored_image.relevance_score,
                    original_size_bytes=compressed[
                        "original_size_bytes"
                    ],
                    optimized_size_bytes=compressed[
                        "optimized_size_bytes"
                    ]
                )
            )

        original_image_count = len(request.images)

        optimized_image_count = len(selected_images)

        image_reduction = (
            100 * (
                original_image_count
                - optimized_image_count
            ) / original_image_count
            if original_image_count else 0.0
        )

        text_reduction = (
            100 * (
                original_tokens - optimized_tokens
            ) / original_tokens
            if original_tokens else 0.0
        )

        selected_tables = packed["tables"]
        estimated_context_tokens = self.counter.count(join_context(optimized_context, selected_tables))
        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        result = MultimodalOptimizationResult(
            optimized_context=optimized_context,

            selected_images=selected_images,
            selected_tables=selected_tables,
            original_table_tokens=original_table_tokens,
            optimized_table_tokens=sum(table.token_count for table in selected_tables),
            estimated_context_tokens=estimated_context_tokens,
            original_image_bytes=original_image_bytes,
            optimized_image_bytes=packed['image_bytes'],

            original_text_tokens=original_tokens,

            optimized_text_tokens=optimized_tokens,

            original_image_count=original_image_count,

            optimized_image_count=optimized_image_count,

            text_reduction_percent=text_reduction,

            image_reduction_percent=image_reduction,

            latency_ms=latency_ms,

            tokenizer=self.counter.encoding_name
        )

        trace = {
            **text_trace,
            **image_trace,

            "original_image_bytes": original_image_bytes,

            "optimized_image_bytes": packed["image_bytes"],

            "image_byte_reduction_percent": (
                100 * (
                    original_image_bytes
                    - packed["image_bytes"]
                ) / original_image_bytes
                if original_image_bytes else 0.0
            ),

            "text_budget_satisfied": (
                estimated_context_tokens <= request.token_budget
            ),

            "image_budget_satisfied": (
                optimized_image_count <= request.max_images
            ),

            "byte_budget_satisfied": (
                packed["image_bytes"] <= byte_budget
            ),

            "retained_text_chunk_ids": [
                item.item_id
                for item in packed["text_items"]
            ],

            "retained_image_ids": [
                image.image_id
                for image in selected_images
            ],

            "tables": table_trace,
            "retained_table_ids": [table.table_id for table in selected_tables],
            "fusion_ranking": [
                {
                    "modality": item.modality,
                    "id": item.item_id,
                    "score": item.fusion_score
                }
                for item in fused
            ]
        }

        if adaptive:
            trace["modality_weights"] = {
                "text": fusion.text_weight, "image": fusion.image_weight, "table": fusion.table_weight,
            }
            retained = {
                "text": set(trace["retained_text_chunk_ids"]), "image": set(trace["retained_image_ids"]),
                "table": set(trace["retained_table_ids"]),
            }
            trace["packing_actions"] = [
                {"modality": item.modality, "id": item.item_id,
                 "action": "retained" if item.item_id in retained[item.modality] else "budget excluded"}
                for item in fused
            ]
            trace["missing_numeric_text"] = sorted(set(text_trace.get("protected_text_ids", ())) - retained["text"])
            trace["model_budget_satisfied"] = True
            if model:
                estimated = ceil(
                    result.optimized_text_tokens * model.text_token_multiplier
                    + self.counter.count(join_context("", selected_tables)) * model.table_token_multiplier
                    + optimized_image_count * model.visual_tokens_per_image
                ) + model.prompt_overhead_tokens + query_tokens
                trace["model_budget_satisfied"] = estimated + model.reserved_output_tokens <= model.context_window
                trace["model_budget"] = {
                    "estimated_prompt_tokens": estimated, "reserved_output_tokens": model.reserved_output_tokens,
                    "context_window": model.context_window, "visual_tokens_per_image_estimate": model.visual_tokens_per_image,
                    "image_cap": max_images, "image_byte_cap": byte_budget,
                }
                result.model_budget = trace["model_budget"]

        return result, trace
