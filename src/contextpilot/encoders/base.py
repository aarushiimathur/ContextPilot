from abc import ABC, abstractmethod
import numpy as np


class BaseEncoder(ABC):

    @abstractmethod
    def encode(self, text: str) -> np.ndarray:
        pass

    @abstractmethod
    def encode_batch(self, texts: list[str]) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def embedding_dimension(self) -> int:
        pass
