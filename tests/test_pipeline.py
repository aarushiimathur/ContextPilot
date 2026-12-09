import pytest
import numpy as np

from contextpilot.core.pipeline import ContextPilot
from contextpilot.schemas import OptimizationRequest


class MockEncoder:

    def encode(self, text):

        text = text.lower()

        if "java" in text or "python" in text:
            return np.array([0.0, 1.0])

        return np.array([1.0, 0.0])

    def encode_batch(self, texts):

        if not texts:
            return np.empty((0, 2))

        return np.array([
            self.encode(text)
            for text in texts
        ])


@pytest.fixture
def engine():

    return ContextPilot(
        encoder=MockEncoder(),
        semantic_threshold=0.90
    )


def test_pipeline_output(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context="Solar energy reduces emissions.",
        token_budget=100
    )

    result = engine.optimize(request)

    assert result.optimized_context
    assert result.original_tokens > 0


def test_remove_irrelevant_context(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context=(
            "Solar energy reduces emissions. "
            "Java supports OOP."
        ),
        token_budget=100
    )

    result = engine.optimize(request)

    assert "Java" not in result.optimized_context


def test_remove_exact_duplicates(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context=(
            "Solar energy reduces emissions. "
            "Solar energy reduces emissions."
        ),
        token_budget=100
    )

    result, trace = engine.optimize_with_trace(request)

    assert trace["exact_duplicates_removed"] == 1
    assert result.optimized_context.count(
        "Solar energy reduces emissions."
    ) == 1


def test_pipeline_budget(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context="Solar energy reduces emissions.",
        token_budget=3
    )

    result = engine.optimize(request)

    assert result.optimized_tokens <= 3


def test_pipeline_compression(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context=(
            "It is important to note that solar energy "
            "reduces emissions."
        ),
        token_budget=100
    )

    result, trace = engine.optimize_with_trace(request)

    assert trace["compression_tokens_saved"] > 0
    assert result.token_reduction_percent > 0


def test_all_irrelevant(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context="Java supports OOP.",
        token_budget=100
    )

    result = engine.optimize(request)

    assert result.optimized_context == ""
    assert result.optimized_tokens == 0


def test_trace_metrics(engine):

    request = OptimizationRequest(
        query="Solar energy",
        context="Solar energy reduces emissions.",
        token_budget=100
    )

    result, trace = engine.optimize_with_trace(request)

    assert trace["budget_satisfied"] is True
    assert trace["latency_ms"] >= 0

    assert trace["tokens_saved"] == (
        result.original_tokens
        - result.optimized_tokens
    )


def test_protect_distinct_numbers(engine):

    request = OptimizationRequest(
        query="Solar energy production",
        context=(
            "Solar energy production increased by 10%. "
            "Solar energy production increased by 20%."
        ),
        token_budget=100
    )

    result = engine.optimize(request)

    assert "10%" in result.optimized_context
    assert "20%" in result.optimized_context
