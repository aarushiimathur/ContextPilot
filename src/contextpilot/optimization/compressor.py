import re
from dataclasses import replace

from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.tokenization.counter import TokenCounter


class ContextCompressor:

    def __init__(self, counter=None):

        self.counter = counter or TokenCounter()

        self.rules = [
            (r"^It is important to note that\s+", ""),
            (r"^It should be noted that\s+", ""),
            (r"^It is worth noting that\s+", ""),
            (r"\bin order to\b", "to"),
            (r"\bat this point in time\b", "currently"),
            (r"\bon a daily basis\b", "daily"),
            (r"\bon a weekly basis\b", "weekly"),
            (r"\bon a monthly basis\b", "monthly")
        ]

    def compress_text(self, text: str) -> str:

        original = text
        compressed = text.strip()

        for pattern, replacement in self.rules:

            compressed = re.sub(
                pattern,
                replacement,
                compressed,
                flags=re.IGNORECASE
            )

        compressed = re.sub(r"[ \t]+", " ", compressed)
        compressed = compressed.strip()

        if compressed:
            compressed = compressed[0].upper() + compressed[1:]

        if not compressed:
            return original

        if self.counter.count(compressed) >= self.counter.count(original):
            return original

        return compressed

    def compress(
        self,
        scored_chunks: list[ScoredChunk]
    ) -> list[ScoredChunk]:

        results = []

        for item in scored_chunks:

            compressed_text = self.compress_text(
                item.chunk.text
            )

            compressed_chunk = replace(
                item.chunk,
                text=compressed_text,
                token_count=self.counter.count(
                    compressed_text
                )
            )

            results.append(
                ScoredChunk(
                    chunk=compressed_chunk,
                    relevance_score=item.relevance_score
                )
            )

        return results
