from dataclasses import dataclass

from contextpilot.preprocessing.chunk import ContextChunk


@dataclass
class ScoredChunk:
    chunk: ContextChunk
    relevance_score: float
