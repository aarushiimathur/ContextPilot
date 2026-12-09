import re

from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.tokenization.counter import TokenCounter


class ContextSegmenter:

    def __init__(self, max_tokens=128):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        self.counter = TokenCounter()
        self.max_tokens = max_tokens

    def split_sentences(self, text):
        return re.split(r"(?<=[.!?])\s+", text)

    def split_paragraphs(self, text):
        return re.split(r"\n\s*\n", text)

    def split_tokens(self, text):
        # Split without breaking Unicode characters.
        chunks = []
        start = 0

        while start < len(text):
            end = len(text)

            while self.counter.count(text[start:end]) > self.max_tokens:
                if end - start <= 1:
                    raise ValueError(
                        "Token limit too small for a character"
                    )

                end = start + max(1, (end - start) // 2)

            chunks.append(text[start:end])
            start = end

        return chunks

    def segment(self, text, strategy="sentence"):

        if strategy not in ("sentence", "paragraph", "token"):
            raise ValueError("Invalid segmentation strategy")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text).strip()

        if not text:
            return []

        if strategy == "sentence":
            raw_chunks = self.split_sentences(text)

        elif strategy == "paragraph":
            raw_chunks = self.split_paragraphs(text)

        else:
            raw_chunks = self.split_tokens(text)

        chunks = []

        for raw_chunk in raw_chunks:

            raw_chunk = raw_chunk.strip()

            if not raw_chunk:
                continue

            if self.counter.count(raw_chunk) > self.max_tokens:
                parts = self.split_tokens(raw_chunk)
            else:
                parts = [raw_chunk]

            for part in parts:
                if not part.strip():
                    continue

                chunks.append(
                    ContextChunk(
                        chunk_id=len(chunks) + 1,
                        text=part,
                        token_count=self.counter.count(part),
                        strategy=strategy
                    )
                )

        return chunks
