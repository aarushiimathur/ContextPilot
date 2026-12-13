import hashlib


class ExactImageDeduplicator:

    @staticmethod
    def calculate_hash(path):

        digest = hashlib.sha256()

        with open(path, "rb") as file:

            for block in iter(
                lambda: file.read(65536),
                b""
            ):
                digest.update(block)

        return digest.hexdigest()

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

        seen = set()
        retained = []

        for item in ranked:

            image_hash = self.calculate_hash(
                item.image.path
            )

            # Preserve distinct annotations attached
            # to otherwise identical image files.

            signature = (
                image_hash,
                item.image.caption.strip(),
                item.image.extracted_text.strip(),
                repr(sorted(item.image.metadata.items()))
            )

            if signature in seen:
                continue

            seen.add(signature)
            retained.append(item)

        return retained
