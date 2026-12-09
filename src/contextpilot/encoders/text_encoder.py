import numpy as np
from sentence_transformers import SentenceTransformer

from contextpilot.encoders.base import BaseEncoder


class TextEncoder(BaseEncoder):

    def __init__(
        self,
        model_name="sentence-transformers/multi-qa-distilbert-cos-v1",
        device="cpu",
        batch_size=32
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            model_name,
            device=device
        )

    @property
    def embedding_dimension(self) -> int:
        return self.model.get_embedding_dimension()

    def encode(self, text: str) -> np.ndarray:

        if not text.strip():
            raise ValueError("Text cannot be empty")

        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32
            )

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot be empty")

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings
