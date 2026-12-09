from contextpilot.optimization.compressor import ContextCompressor
from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk


def test_remove_filler():

    compressor = ContextCompressor()

    result = compressor.compress_text(
        "It is important to note that solar energy reduces emissions."
    )

    assert result == "Solar energy reduces emissions."


def test_phrase_compression():

    compressor = ContextCompressor()

    result = compressor.compress_text(
        "Companies use automation in order to reduce costs."
    )

    assert result == "Companies use automation to reduce costs."


def test_preserve_numbers():

    compressor = ContextCompressor()

    result = compressor.compress_text(
        "It should be noted that revenue increased by 15%."
    )

    assert "15%" in result


def test_preserve_negation():

    compressor = ContextCompressor()

    result = compressor.compress_text(
        "It is important to note that the treatment is not effective."
    )

    assert "not effective" in result


def test_no_unnecessary_changes():

    compressor = ContextCompressor()

    text = "Solar energy reduces emissions."

    assert compressor.compress_text(text) == text


def test_empty_text():

    compressor = ContextCompressor()

    assert compressor.compress_text("") == ""


def test_chunk_metadata():

    compressor = ContextCompressor()

    text = "It should be noted that solar energy reduces emissions."

    item = ScoredChunk(
        chunk=ContextChunk(
            chunk_id=1,
            text=text,
            token_count=compressor.counter.count(text),
            strategy="sentence"
        ),
        relevance_score=0.9
    )

    result = compressor.compress([item])[0]

    assert result.chunk.chunk_id == 1
    assert result.relevance_score == 0.9
    assert result.chunk.token_count < item.chunk.token_count
    assert result.chunk.strategy == "sentence"
