from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.tokenization.counter import TokenCounter


class TokenBudgetManager:

    def __init__(self, counter=None):

        self.counter = counter or TokenCounter()

    @staticmethod
    def build_context(chunks):

        ordered = sorted(
            chunks,
            key=lambda item: item.chunk.chunk_id
        )

        return " ".join(
            item.chunk.text for item in ordered
        )

    def pack(
        self,
        scored_chunks: list[ScoredChunk],
        token_budget: int
    ) -> list[ScoredChunk]:

        if token_budget <= 0:
            raise ValueError("Token budget must be positive")

        ranked = sorted(
            scored_chunks,
            key=lambda item: item.relevance_score,
            reverse=True
        )

        selected = []

        for item in ranked:

            candidate = selected + [item]

            candidate_context = self.build_context(
                candidate
            )

            token_count = self.counter.count(
                candidate_context
            )

            if token_count <= token_budget:
                selected.append(item)

        return sorted(
            selected,
            key=lambda item: item.chunk.chunk_id
        )
