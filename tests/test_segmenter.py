import pytest

from contextpilot.preprocessing.segmenter import ContextSegmenter


def test_sentence_segmentation():
    segmenter = ContextSegmenter()
    chunks = segmenter.segment(
        "First sentence. Second sentence."
    )

    assert len(chunks) == 2


def test_paragraph_segmentation():
    segmenter = ContextSegmenter()
    chunks = segmenter.segment(
        "First paragraph.\n\nSecond paragraph.",
        strategy="paragraph"
    )

    assert len(chunks) == 2


def test_token_segmentation():
    segmenter = ContextSegmenter(max_tokens=5)

    chunks = segmenter.segment(
        "Renewable energy helps protect the environment.",
        strategy="token"
    )

    assert len(chunks) > 1
    assert all(c.token_count <= 5 for c in chunks)


def test_empty_context():
    segmenter = ContextSegmenter()

    assert segmenter.segment("   ") == []


def test_chunk_ids():
    segmenter = ContextSegmenter()
    chunks = segmenter.segment("One. Two. Three.")

    assert [c.chunk_id for c in chunks] == [1, 2, 3]


def test_token_count():
    segmenter = ContextSegmenter()
    chunks = segmenter.segment("Hello world.")

    assert chunks[0].token_count == segmenter.counter.count(
        chunks[0].text
    )


def test_invalid_strategy():
    segmenter = ContextSegmenter()

    with pytest.raises(ValueError):
        segmenter.segment("Sample text", strategy="invalid")


def test_long_sentence():
    segmenter = ContextSegmenter(max_tokens=5)

    chunks = segmenter.segment(
        "Renewable energy provides numerous benefits "
        "for society and the natural environment."
    )

    assert all(c.token_count <= 5 for c in chunks)


def test_invalid_token_limit():
    with pytest.raises(ValueError):
        ContextSegmenter(max_tokens=0)
