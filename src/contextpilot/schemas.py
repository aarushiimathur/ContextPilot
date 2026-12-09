from pydantic import BaseModel, Field, field_validator


class OptimizationRequest(BaseModel):
    query: str
    context: str
    token_budget: int = Field(default=512, gt=0)

    @field_validator("query", "context")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must not be blank")
        return value


class OptimizationResult(BaseModel):
    optimized_context: str
    original_tokens: int = Field(ge=0)
    optimized_tokens: int = Field(ge=0)
    token_reduction_percent: float
    tokenizer: str
