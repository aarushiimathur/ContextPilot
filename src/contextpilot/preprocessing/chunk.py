from dataclasses import dataclass


@dataclass
class ContextChunk:
    chunk_id: int
    text: str
    token_count: int
    strategy: str