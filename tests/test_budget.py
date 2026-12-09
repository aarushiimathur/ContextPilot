import pytest

from contextpilot.preprocessing.chunk import ContextChunk
from contextpilot.scoring.scored_chunk import ScoredChunk
from contextpilot.tokenization.budget import TokenBudgetManager


def make_item(chunk_id, text, score):

    manager = TokenBudgetManager()

    return ScoredChunk(
        chunk=ContextChunk(
            chunk_id=chunk_id,
            text=text,
            token_count=manager.counter.count(text),
            strategy="sentence"
        ),
        relevance_score=score
    )


def test_budget_compliance():

    manager = TokenBudgetManager()

    items = [
        make_item(1, "Solar energy reduces emissions.", 0.9),
        make_item(2, "Wind energy creates jobs.", 0.8)
    ]

    selected = manager.pack(items, 8)

    context = manager.build_context(selected)

    assert manager.counter.count(context) <= 8


def test_prioritize_relevance():

    manager = TokenBudgetManager()

    items = [
        make_item(1, "Wind energy.", 0.4),
        make_item(2, "Solar energy.", 0.9)
    ]

    budget = items[1].chunk.token_count

    selected = manager.pack(items, budget)

    assert selected[0].chunk.chunk_id == 2
    assert len(selected) == 1


def test_preserve_original_order():

    manager = TokenBudgetManager()

    items = [
        make_item(1, "First sentence.", 0.4),
        make_item(2, "Second sentence.", 0.9)
    ]

    selected = manager.pack(items, 100)

    assert [
        item.chunk.chunk_id
        for item in selected
    ] == [1, 2]


def test_empty_input():

    manager = TokenBudgetManager()

    assert manager.pack([], 10) == []


def test_invalid_budget():

    manager = TokenBudgetManager()

    with pytest.raises(ValueError):
        manager.pack([], 0)


def test_oversized_chunk():

    manager = TokenBudgetManager()

    items = [
        make_item(
            1,
            "Renewable energy reduces greenhouse gas emissions.",
            0.9
        )
    ]

    assert manager.pack(items, 1) == []


def test_skip_oversized_and_continue():

    manager = TokenBudgetManager()

    items = [
        make_item(
            1,
            "Renewable energy reduces greenhouse gas emissions.",
            0.9
        ),
        make_item(2, "Solar.", 0.8)
    ]

    budget = items[1].chunk.token_count

    selected = manager.pack(items, budget)

    assert len(selected) == 1
    assert selected[0].chunk.chunk_id == 2
