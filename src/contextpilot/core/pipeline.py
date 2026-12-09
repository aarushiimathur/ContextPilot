import time

from contextpilot.schemas import (
    OptimizationRequest,
    OptimizationResult
)

from contextpilot.tokenization.counter import TokenCounter
from contextpilot.tokenization.budget import TokenBudgetManager
from contextpilot.preprocessing.segmenter import ContextSegmenter
from contextpilot.encoders.text_encoder import TextEncoder
from contextpilot.scoring.relevance import RelevanceScorer

from contextpilot.optimization.exact_dedup import ExactDeduplicator
from contextpilot.optimization.semantic_dedup import SemanticDeduplicator
from contextpilot.optimization.compressor import ContextCompressor


class ContextPilot:

    def __init__(
        self,
        relevance_threshold=0.35,
        semantic_threshold=0.90,
        max_chunk_tokens=128,
        segmentation_strategy="sentence",
        encoder=None
    ):

        self.counter = TokenCounter()

        self.segmenter = ContextSegmenter(
            max_tokens=max_chunk_tokens
        )

        self.encoder = (
            encoder if encoder is not None
            else TextEncoder()
        )

        self.scorer = RelevanceScorer(
            threshold=relevance_threshold
        )

        self.exact_deduplicator = ExactDeduplicator()

        self.semantic_deduplicator = SemanticDeduplicator(
            threshold=semantic_threshold
        )

        self.compressor = ContextCompressor(
            counter=self.counter
        )

        self.budget_manager = TokenBudgetManager(
            counter=self.counter
        )

        self.segmentation_strategy = segmentation_strategy

    def optimize(
        self,
        request: OptimizationRequest
    ) -> OptimizationResult:

        result, _ = self.optimize_with_trace(request)

        return result

    def optimize_with_trace(
        self,
        request: OptimizationRequest
    ):

        start_time = time.perf_counter()

        # 1. Count original tokens

        original_tokens = self.counter.count(
            request.context
        )

        # 2. Segment context

        chunks = self.segmenter.segment(
            request.context,
            strategy=self.segmentation_strategy
        )

        # 3. Generate embeddings

        query_embedding = self.encoder.encode(
            request.query
        )

        chunk_embeddings = self.encoder.encode_batch(
            [chunk.text for chunk in chunks]
        )

        embeddings_by_id = {
            chunk.chunk_id: embedding
            for chunk, embedding in zip(
                chunks,
                chunk_embeddings
            )
        }

        # 4. Relevance scoring

        scored_chunks = self.scorer.score(
            query_embedding,
            chunk_embeddings,
            chunks
        )

        ranked_chunks = self.scorer.rank(
            scored_chunks
        )

        relevant_chunks = self.scorer.filter(
            ranked_chunks
        )

        # 5. Exact deduplication

        exact_unique = self.exact_deduplicator.deduplicate(
            relevant_chunks
        )

        # 6. Semantic deduplication

        semantic_unique = self.semantic_deduplicator.deduplicate(
            exact_unique,
            embeddings_by_id
        )

        # 7. Context compression

        compressed_chunks = self.compressor.compress(
            semantic_unique
        )

        # 8. Token-budget management

        selected_chunks = self.budget_manager.pack(
            compressed_chunks,
            request.token_budget
        )

        # 9. Build final context

        optimized_context = self.budget_manager.build_context(
            selected_chunks
        )

        optimized_tokens = self.counter.count(
            optimized_context
        )

        reduction = self.counter.reduction_percent(
            request.context,
            optimized_context
        )

        # 10. Create output

        result = OptimizationResult(
            optimized_context=optimized_context,
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            token_reduction_percent=reduction,
            tokenizer=self.counter.encoding_name
        )

        elapsed = time.perf_counter() - start_time

        # 11. Diagnostic information

        trace = {
            "original_chunks": len(chunks),

            "after_relevance": len(relevant_chunks),

            "after_exact_dedup": len(exact_unique),

            "after_semantic_dedup": len(semantic_unique),

            "after_compression": len(compressed_chunks),

            "retained_chunks": len(selected_chunks),

            "relevance_removed": (
                len(chunks) - len(relevant_chunks)
            ),

            "exact_duplicates_removed": (
                len(relevant_chunks) - len(exact_unique)
            ),

            "semantic_duplicates_removed": (
                len(exact_unique) - len(semantic_unique)
            ),

            "budget_removed": (
                len(compressed_chunks) - len(selected_chunks)
            ),

            "tokens_saved": (
                original_tokens - optimized_tokens
            ),

            "compression_tokens_saved": (
                sum(c.chunk.token_count for c in semantic_unique)
                - sum(c.chunk.token_count for c in compressed_chunks)
            ),

            "budget_satisfied": (
                optimized_tokens <= request.token_budget
            ),

            "latency_ms": elapsed * 1000,

            "retained_chunk_ids": [
                item.chunk.chunk_id
                for item in selected_chunks
            ],

            "relevance_scores": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "text": item.chunk.text,
                    "score": item.relevance_score
                }
                for item in ranked_chunks
            ]
        }

        return result, trace
