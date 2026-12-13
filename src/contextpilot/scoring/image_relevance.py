from dataclasses import dataclass

import numpy as np

from contextpilot.multimodal_schemas import ImageInput


@dataclass
class ScoredImage:

    image: ImageInput

    relevance_score: float | None

    embedding: np.ndarray | None = None


class ImageRelevanceScorer:

    def __init__(
        self,
        text_encoder,
        ocr=None,
        threshold=0.35
    ):

        if not -1 <= threshold <= 1:
            raise ValueError("Invalid relevance threshold")

        self.text_encoder = text_encoder
        self.ocr = ocr
        self.threshold = threshold

    def describe(self, image):

        parts = [
            image.caption,
            image.extracted_text,
            str(image.metadata.get("title", "")),
            str(image.metadata.get("description", ""))
        ]

        return " ".join(
            part.strip()
            for part in parts
            if part.strip()
        )

    def score(self, query, images):

        if not images:
            return []

        query_embedding = self.text_encoder.encode(query)

        results = []

        for image in images:

            if (
                not image.extracted_text.strip()
                and self.ocr is not None
                and self.ocr.is_available()
            ):

                try:
                    extracted = self.ocr.extract(image.path)

                    image = image.model_copy(
                        update={"extracted_text": extracted}
                    )

                except (
                    RuntimeError,
                    OSError,
                    ValueError
                ):
                    pass

            description = self.describe(image)

            if not description:

                results.append(
                    ScoredImage(image, None)
                )

                continue

            embedding = self.text_encoder.encode(
                description
            )

            score = float(
                np.clip(
                    np.dot(query_embedding, embedding),
                    -1.0,
                    1.0
                )
            )

            results.append(
                ScoredImage(image, score)
            )

        return results

    def filter(self, scored_images):

        return [
            item for item in scored_images

            if item.relevance_score is None
            or item.relevance_score >= self.threshold
        ]

    def rank(self, scored_images):

        return sorted(
            scored_images,
            key=lambda item: (
                item.relevance_score
                if item.relevance_score is not None
                else -1.0
            ),
            reverse=True
        )
