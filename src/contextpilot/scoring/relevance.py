import numpy as np

from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk


class RelevanceScorer:

    def __init__(self, threshold=0.35):

        if not -1 <= threshold <= 1:
            raise ValueError("Threshold must be between -1 and 1")

        self.threshold = threshold

    def calculate_similarity(
        self,
        query_embedding,
        chunk_embeddings
    ):

        query = np.asarray(query_embedding, dtype=np.float32)
        embeddings = np.asarray(
            chunk_embeddings, dtype=np.float32
        )

        if query.ndim != 1 or embeddings.ndim != 2:
            raise ValueError("Invalid embedding shape")

        if query.shape[0] != embeddings.shape[1]:
            raise ValueError("Embedding dimensions must match")

        if not np.isfinite(query).all() or not np.isfinite(embeddings).all():
            raise ValueError("Embeddings must be finite")

        query_norm = np.linalg.norm(query)

        if query_norm == 0:
            raise ValueError("Query embedding cannot be zero")

        chunk_norms = np.linalg.norm(
            embeddings, axis=1
        )

        denominators = query_norm * chunk_norms

        scores = np.divide(
            embeddings @ query,
            denominators,
            out=np.zeros(len(embeddings), dtype=np.float32),
            where=denominators > 0
        )

        return np.clip(scores, -1.0, 1.0)

    def score(
        self,
        query_embedding,
        chunk_embeddings,
        chunks: list[ContextChunk]
    ) -> list[ScoredChunk]:

        if len(chunks) != len(chunk_embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        if not chunks:
            return []

        scores = self.calculate_similarity(
            query_embedding,
            chunk_embeddings
        )

        return [
            ScoredChunk(
                chunk=chunk,
                relevance_score=float(score)
            )
            for chunk, score in zip(chunks, scores)
        ]

    def rank(self, scored_chunks):

        return sorted(
            scored_chunks,
            key=lambda item: item.relevance_score,
            reverse=True
        )

    def filter(self, scored_chunks):

        return [
            item for item in scored_chunks
            if item.relevance_score >= self.threshold
        ]
