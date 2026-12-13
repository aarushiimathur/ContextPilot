import json

import numpy as np


class SemanticImageDeduplicator:

    def __init__(self, threshold=0.95):

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid similarity threshold")

        self.threshold = threshold

    @staticmethod
    def cosine_similarity(a, b):

        a = np.asarray(a)
        b = np.asarray(b)

        denominator = (
            np.linalg.norm(a) * np.linalg.norm(b)
        )

        if denominator == 0:
            return 0.0

        return float(
            np.clip(
                np.dot(a, b) / denominator,
                -1.0,
                1.0
            )
        )

    @staticmethod
    def factual_signature(image):

        metadata = image.metadata

        # Only trust explicitly verified structured facts.

        if metadata.get("facts_verified") is not True:
            return None

        facts = metadata.get("facts")

        if not isinstance(facts, dict) or not facts:
            return None

        return json.dumps(
            facts,
            sort_keys=True,
            ensure_ascii=False
        )

    def same_facts(self, image_a, image_b):

        signature_a = self.factual_signature(image_a)
        signature_b = self.factual_signature(image_b)

        return (
            signature_a is not None
            and signature_b is not None
            and signature_a == signature_b
        )

    def deduplicate(self, scored_images):

        ranked = sorted(
            scored_images,
            key=lambda item: (
                item.relevance_score
                if item.relevance_score is not None
                else -1.0
            ),
            reverse=True
        )

        retained = []

        for candidate in ranked:

            duplicate = False

            for existing in retained:

                if (
                    candidate.embedding is None
                    or existing.embedding is None
                ):
                    continue

                similarity = self.cosine_similarity(
                    candidate.embedding,
                    existing.embedding
                )

                if (
                    similarity >= self.threshold

                    and self.same_facts(
                        candidate.image,
                        existing.image
                    )

                    and candidate.image.extracted_text.strip()
                    == existing.image.extracted_text.strip()

                    and candidate.image.caption.strip()
                    == existing.image.caption.strip()
                ):

                    duplicate = True
                    break

            if not duplicate:
                retained.append(candidate)

        return retained
