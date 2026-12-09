import pytest
import numpy as np

from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.optimization.semantic_dedup import SemanticDeduplicator


def make_item(chunk_id, text, score=0.8):

    return ScoredChunk(
        chunk=ContextChunk(
            chunk_id=chunk_id,
            text=text,
            token_count=5,
            strategy="sentence"
        ),
        relevance_score=score
    )


def test_semantic_duplicate():

    deduplicator = SemanticDeduplicator(threshold=0.9)

    items = [
        make_item(1, "Solar energy reduces emissions."),
        make_item(2, "Solar energy lowers emissions.")
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([0.99, 0.01])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 1


def test_different_meaning():

    deduplicator = SemanticDeduplicator()

    items = [
        make_item(1, "Solar energy"),
        make_item(2, "Java programming")
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([0.0, 1.0])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 2


def test_protect_distinct_numbers():

    deduplicator = SemanticDeduplicator()

    items = [
        make_item(1, "Revenue increased by 10%."),
        make_item(2, "Revenue increased by 20%.")
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([1.0, 0.0])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 2


def test_protect_negation():

    deduplicator = SemanticDeduplicator()

    items = [
        make_item(1, "The treatment is effective."),
        make_item(2, "The treatment is not effective.")
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([1.0, 0.0])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 2


def test_protect_direction():

    deduplicator = SemanticDeduplicator()

    items = [
        make_item(1, "Revenue increased."),
        make_item(2, "Revenue decreased.")
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([1.0, 0.0])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 2


def test_keep_highest_relevance():

    deduplicator = SemanticDeduplicator()

    items = [
        make_item(1, "Solar energy", 0.4),
        make_item(2, "Solar power", 0.9)
    ]

    embeddings = {
        1: np.array([1.0, 0.0]),
        2: np.array([1.0, 0.0])
    }

    results = deduplicator.deduplicate(items, embeddings)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == 2


def test_invalid_threshold():

    with pytest.raises(ValueError):
        SemanticDeduplicator(threshold=1.5)


def test_empty_input():

    deduplicator = SemanticDeduplicator()

    assert deduplicator.deduplicate([], {}) == []


def test_zero_vector():

    deduplicator = SemanticDeduplicator()

    similarity = deduplicator.cosine_similarity(
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0])
    )

    assert similarity == 0.0
