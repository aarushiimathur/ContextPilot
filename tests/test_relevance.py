import pytest
import numpy as np

from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.scoring.relevance import RelevanceScorer


def make_chunk(chunk_id, text):

    return ContextChunk(
        chunk_id=chunk_id,
        text=text,
        token_count=5,
        strategy="sentence"
    )


def test_identical_similarity():

    scorer = RelevanceScorer()

    scores = scorer.calculate_similarity(
        np.array([1, 0]),
        np.array([[1, 0]])
    )

    assert np.isclose(scores[0], 1.0)


def test_orthogonal_similarity():

    scorer = RelevanceScorer()

    scores = scorer.calculate_similarity(
        np.array([1, 0]),
        np.array([[0, 1]])
    )

    assert np.isclose(scores[0], 0.0)


def test_opposite_similarity():

    scorer = RelevanceScorer()

    scores = scorer.calculate_similarity(
        np.array([1, 0]),
        np.array([[-1, 0]])
    )

    assert np.isclose(scores[0], -1.0)


def test_score_assignment():

    scorer = RelevanceScorer()

    chunks = [
        make_chunk(1, "Solar energy"),
        make_chunk(2, "Java programming")
    ]

    results = scorer.score(
        np.array([1, 0]),
        np.array([[1, 0], [0, 1]]),
        chunks
    )

    assert len(results) == 2
    assert results[0].relevance_score > results[1].relevance_score


def test_ranking():

    scorer = RelevanceScorer()

    chunks = [
        ScoredChunk(make_chunk(1, "A"), 0.3),
        ScoredChunk(make_chunk(2, "B"), 0.9),
        ScoredChunk(make_chunk(3, "C"), 0.6)
    ]

    ranked = scorer.rank(chunks)

    assert [
        item.chunk.chunk_id for item in ranked
    ] == [2, 3, 1]


def test_filtering():

    scorer = RelevanceScorer(threshold=0.5)

    chunks = [
        ScoredChunk(make_chunk(1, "A"), 0.8),
        ScoredChunk(make_chunk(2, "B"), 0.2)
    ]

    filtered = scorer.filter(chunks)

    assert len(filtered) == 1
    assert filtered[0].chunk.chunk_id == 1


def test_invalid_threshold():

    with pytest.raises(ValueError):
        RelevanceScorer(threshold=1.5)


def test_embedding_count_mismatch():

    scorer = RelevanceScorer()

    with pytest.raises(ValueError):
        scorer.score(
            np.array([1, 0]),
            np.array([[1, 0]]),
            []
        )
