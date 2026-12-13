from contextpilot.optimization.table_compressor import join_context
from contextpilot.tokenization.counter import TokenCounter


class MultimodalBudgetManager:

    def __init__(self, counter=None):

        self.counter = counter or TokenCounter()

    @staticmethod
    def build_context(text_items):

        ordered = sorted(
            text_items,
            key=lambda item: item.payload.chunk.chunk_id
        )

        return " ".join(
            item.payload.chunk.text
            for item in ordered
        )

    def pack(
        self,
        fused_items,
        token_budget,
        max_images,
        max_image_bytes,
        compressed_images,
        *,
        model_tokens=None,
        visual_tokens=0,
        text_multiplier=1.0,
        table_multiplier=1.0,
        priority=None,
    ):

        if token_budget <= 0:
            raise ValueError("Invalid text budget")

        if max_images < 0 or max_image_bytes < 0:
            raise ValueError("Invalid image budget")

        selected_text = []
        selected_images = []
        selected_tables = []

        image_bytes = 0

        def fits(text, tables, image_count):
            if self.counter.count(join_context(text, tables)) > token_budget:
                return False
            if model_tokens is None:
                return True
            estimate = (
                self.counter.count(text) * text_multiplier
                + self.counter.count(join_context("", tables)) * table_multiplier
                + image_count * visual_tokens
            )
            return estimate <= model_tokens

        ranked = sorted(
            fused_items,
            key=priority or (lambda item: item.fusion_score),
            reverse=True
        )

        for item in ranked:

            if item.modality == "text":

                candidate = selected_text + [item]

                context = self.build_context(candidate)

                if fits(context, selected_tables, len(selected_images)):

                    selected_text.append(item)

            elif item.modality == "table":
                context = self.build_context(selected_text)
                table = item.payload.fit(
                    self.counter,
                    lambda option: fits(context, [*selected_tables, option], len(selected_images)),
                )
                if table is not None:
                    selected_tables.append(table)

            elif item.modality == "image":

                if len(selected_images) >= max_images:
                    continue

                compressed = compressed_images[item.item_id]

                size = compressed["optimized_size_bytes"]

                if image_bytes + size > max_image_bytes:
                    continue
                if model_tokens is not None and not fits(
                    self.build_context(selected_text), selected_tables, len(selected_images) + 1
                ):
                    continue

                selected_images.append(item)

                image_bytes += size

        return {
            "text_items": selected_text,

            "image_items": selected_images,
            "tables": selected_tables,

            "optimized_context": self.build_context(
                selected_text
            ),

            "image_bytes": image_bytes
        }
