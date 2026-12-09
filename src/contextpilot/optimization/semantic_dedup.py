import re
import numpy as np

from contextpilot.scoring.scored_chunk import ScoredChunk


class SemanticDeduplicator:

    def __init__(self, threshold=0.90):

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1"
            )

        self.threshold = threshold

    @staticmethod
    def cosine_similarity(a, b):

        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)

        denominator = np.linalg.norm(a) * np.linalg.norm(b)

        if denominator == 0:
            return 0.0

        return float(
            np.clip(np.dot(a, b) / denominator, -1, 1)
        )

    @staticmethod
    def extract_numbers(text):

        return re.findall(
            r"[-+]?\d[\d,]*(?:\.\d+)?%?",
            text
        )

    @staticmethod
    def has_negation(text):

        pattern = (
            r"\b(?:not|no|never|without|neither|nor|cannot)\b"
            r"|n['’]t\b"
        )

        return bool(
            re.search(pattern, text.lower())
        )

    @staticmethod
    def extract_direction(text):

        text = text.lower()
        directions = set()

        increase_pattern = (
            r"\b(?:increase\w*|rise|rises|rose|risen|"
            r"growth|grow\w*|higher|gain\w*)\b"
        )

        decrease_pattern = (
            r"\b(?:decrease\w*|declin\w*|fall\w*|fell|"
            r"lower\w*|reduc\w*|drop\w*)\b"
        )

        if re.search(increase_pattern, text):
            directions.add("increase")

        if re.search(decrease_pattern, text):
            directions.add("decrease")

        return directions

    def contains_distinct_facts(self, text_a, text_b):

        if self.extract_numbers(text_a) != self.extract_numbers(text_b):
            return True

        if self.has_negation(text_a) != self.has_negation(text_b):
            return True

        direction_a = self.extract_direction(text_a)
        direction_b = self.extract_direction(text_b)

        if direction_a and direction_b and direction_a != direction_b:
            return True

        return False

    def deduplicate(
        self,
        scored_chunks: list[ScoredChunk],
        embeddings_by_id: dict[int, np.ndarray]
    ) -> list[ScoredChunk]:

        ranked_chunks = sorted(
            scored_chunks,
            key=lambda item: item.relevance_score,
            reverse=True
        )

        retained = []

        for candidate in ranked_chunks:

            candidate_embedding = embeddings_by_id[
                candidate.chunk.chunk_id
            ]

            is_duplicate = False

            for existing in retained:

                existing_embedding = embeddings_by_id[
                    existing.chunk.chunk_id
                ]

                similarity = self.cosine_similarity(
                    candidate_embedding,
                    existing_embedding
                )

                if similarity >= self.threshold:

                    distinct_facts = self.contains_distinct_facts(
                        candidate.chunk.text,
                        existing.chunk.text
                    )

                    if not distinct_facts:
                        is_duplicate = True
                        break

            if not is_duplicate:
                retained.append(candidate)

        return retained
