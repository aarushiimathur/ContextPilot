import pytest
from pydantic import ValidationError
from contextpilot.schemas import OptimizationRequest


def test_valid():
    assert OptimizationRequest(query="Q", context="C").token_budget == 512


@pytest.mark.parametrize("query,context,budget", [(" ","C",1),("Q","",1),("Q","C",0)])
def test_invalid(query, context, budget):
    with pytest.raises(ValidationError):
        OptimizationRequest(query=query, context=context, token_budget=budget)
