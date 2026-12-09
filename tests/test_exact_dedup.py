from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.optimization.exact_dedup import ExactDeduplicator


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


def test_exact_duplicate():

    deduplicator = ExactDeduplicator()

    items = [
        make_item(1, "Solar energy"),
        make_item(2, "Solar energy")
    ]

    assert len(deduplicator.deduplicate(items)) == 1


def test_whitespace_normalization():

    deduplicator = ExactDeduplicator()

    items = [
        make_item(1, "Solar energy"),
        make_item(2, "  Solar   energy  ")
    ]

    assert len(deduplicator.deduplicate(items)) == 1


def test_unique_chunks():

    deduplicator = ExactDeduplicator()

    items = [
        make_item(1, "Solar energy"),
        make_item(2, "Wind energy")
    ]

    assert len(deduplicator.deduplicate(items)) == 2


def test_keep_highest_score():

    deduplicator = ExactDeduplicator()

    items = [
        make_item(1, "Solar energy", 0.4),
        make_item(2, "Solar energy", 0.9)
    ]

    results = deduplicator.deduplicate(items)

    assert results[0].chunk.chunk_id == 2


def test_preserve_numbers():

    deduplicator = ExactDeduplicator()

    items = [
        make_item(1, "Revenue increased by 10%."),
        make_item(2, "Revenue increased by 20%.")
    ]

    assert len(deduplicator.deduplicate(items)) == 2


def test_empty_input():

    deduplicator = ExactDeduplicator()

    assert deduplicator.deduplicate([]) == []
