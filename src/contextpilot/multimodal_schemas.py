from pathlib import Path

from contextpilot.table_schemas import OptimizedTable, TableInput, TableQuery
from contextpilot.core.adaptive import Modality, Strategy

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator
)


class ImageInput(BaseModel):

    image_id: str
    path: Path

    caption: str = ""
    extracted_text: str = ""

    metadata: dict = Field(default_factory=dict)

    @field_validator("image_id")
    @classmethod
    def validate_image_id(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Image ID cannot be empty")

        return value


class MultimodalOptimizationRequest(BaseModel):

    query: str

    context: str = ""

    images: list[ImageInput] = Field(
        default_factory=list
    )

    token_budget: int = Field(
        default=512,
        gt=0
    )

    max_images: int = Field(
        default=5,
        ge=0
    )

    tables: list[TableInput] = Field(default_factory=list)
    table_queries: dict[str, TableQuery] = Field(default_factory=dict)
    max_image_bytes: int | None = Field(default=None, ge=0)
    strategy: Strategy = "fixed"
    required_modalities: set[Modality] = Field(default_factory=set)
    required_sources: dict[Modality, set[str]] = Field(default_factory=dict)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty")

        return value

    @model_validator(mode="after")
    def validate_context(self):

        if not self.context.strip() and not self.images and not self.tables:

            raise ValueError(
                "At least one context modality is required"
            )

        image_ids = [
            image.image_id
            for image in self.images
        ]

        if len(image_ids) != len(set(image_ids)):

            raise ValueError(
                "Image IDs must be unique"
            )

        table_ids = [table.table_id for table in self.tables]
        if len(table_ids) != len(set(table_ids)):
            raise ValueError('Table IDs must be unique')
        if self.table_queries.keys() - set(table_ids):
            raise ValueError('Table queries must refer to supplied tables')
        return self


class OptimizedImage(BaseModel):

    image_id: str
    path: Path

    caption: str = ""
    extracted_text: str = ""

    relevance_score: float | None = Field(
        default=None,
        ge=-1,
        le=1
    )

    original_size_bytes: int = Field(ge=0)

    optimized_size_bytes: int = Field(ge=0)
    source_path: Path | None = None
    metadata: dict = Field(default_factory=dict)


class MultimodalOptimizationResult(BaseModel):

    optimized_context: str

    selected_images: list[OptimizedImage] = Field(
        default_factory=list
    )

    original_text_tokens: int = Field(ge=0)

    optimized_text_tokens: int = Field(ge=0)

    original_image_count: int = Field(ge=0)

    optimized_image_count: int = Field(ge=0)

    text_reduction_percent: float

    image_reduction_percent: float

    latency_ms: float = Field(ge=0)

    tokenizer: str = "cl100k_base"
    selected_tables: list[OptimizedTable] = Field(default_factory=list)
    original_table_tokens: int = Field(default=0, ge=0)
    optimized_table_tokens: int = Field(default=0, ge=0)
    estimated_context_tokens: int = Field(default=0, ge=0)
    original_image_bytes: int = Field(default=0, ge=0)
    optimized_image_bytes: int = Field(default=0, ge=0)
    model_budget: dict = Field(default_factory=dict)

    def build_llm_context(self):
        from contextpilot.optimization.table_compressor import join_context

        return join_context(self.optimized_context, self.selected_tables)
