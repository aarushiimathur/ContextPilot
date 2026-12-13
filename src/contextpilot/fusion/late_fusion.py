from dataclasses import dataclass
from bisect import bisect_left, bisect_right
from math import isfinite
from typing import Any


@dataclass
class FusedItem:

    modality: str

    item_id: str

    relevance_score: float | None

    fusion_score: float

    payload: Any


class LateFusion:

    def __init__(
        self,
        text_weight=0.5,
        image_weight=0.5,
        table_weight=0.5
    ):

        if any(not isfinite(weight) or weight < 0 for weight in (text_weight, image_weight, table_weight)):
            raise ValueError("Weights must be finite and nonnegative")

        total = text_weight + image_weight

        if total <= 0:
            raise ValueError("Weights cannot both be zero")

        self.text_weight = text_weight / total

        self.image_weight = image_weight / total
        self.table_weight = table_weight / total

    def fuse(self, text_chunks, images, tables=(), *, calibrate=False):

        results = []
        scale = 1 + self.table_weight if tables else 1

        for item in text_chunks:

            results.append(
                FusedItem(
                    modality="text",
                    item_id=str(item.chunk.chunk_id),
                    relevance_score=item.relevance_score,
                    fusion_score=(
                        self.text_weight
                        * item.relevance_score / scale
                    ),
                    payload=item
                )
            )

        for item in images:

            score = item.relevance_score

            results.append(
                FusedItem(
                    modality="image",
                    item_id=item.image.image_id,
                    relevance_score=score,
                    fusion_score=(
                        self.image_weight
                        * (score if score is not None else 0.0) / scale
                    ),
                    payload=item
                )
            )

        results.extend(
            FusedItem('table', table.table_id, table.relevance_score,
                      self.table_weight * table.relevance_score / scale, table)
            for table in tables
        )
        if calibrate:
            for modality in ("text", "image", "table"):
                group = [item for item in results if item.modality == modality]
                scores = sorted(item.relevance_score for item in group if item.relevance_score is not None)
                for item in group:
                    score = item.relevance_score
                    if score is None:
                        calibrated = 0.25
                    elif len(scores) < 2:
                        calibrated = (score + 1) / 2
                    else:
                        rank = (bisect_left(scores, score) + bisect_right(scores, score) - 1) / (2 * (len(scores) - 1))
                        calibrated = 0.75 * (score + 1) / 2 + 0.25 * rank
                    item.fusion_score = calibrated * getattr(self, f"{modality}_weight") / scale
        return sorted(
            results,
            key=lambda item: item.fusion_score,
            reverse=True
        )
