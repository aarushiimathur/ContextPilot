import re
import unicodedata

from contextpilot.scoring.scored_chunk import ScoredChunk


class ExactDeduplicator:

    @staticmethod
    def normalize(text: str) -> str:

        text = unicodedata.normalize("NFC", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def deduplicate(
        self,
        scored_chunks: list[ScoredChunk]
    ) -> list[ScoredChunk]:

        seen = set()
        unique_chunks = []

        ranked_chunks = sorted(
            scored_chunks,
            key=lambda item: item.relevance_score,
            reverse=True
        )

        for item in ranked_chunks:

            normalized_text = self.normalize(
                item.chunk.text
            )

            if normalized_text in seen:
                continue

            seen.add(normalized_text)
            unique_chunks.append(item)

        return unique_chunks
