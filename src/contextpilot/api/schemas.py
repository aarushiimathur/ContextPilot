from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from contextpilot.core.adaptive import Modality, Strategy
from contextpilot.multimodal_schemas import MultimodalOptimizationResult
from contextpilot.table_schemas import TableInput, TableQuery


Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Threshold = Annotated[float, Field(ge=-1, le=1)]
Weight = Annotated[float, Field(ge=0, le=10)]


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Options(InputModel):
    strategy: Strategy | None = None
    token_budget: int | None = Field(None, ge=1, le=32768)
    max_images: int | None = Field(None, ge=0, le=12)
    max_image_bytes: int | None = Field(None, ge=0, le=32 * 1024**2)
    text_threshold: Threshold = 0.35
    image_threshold: Threshold = 0.35
    table_threshold: Threshold = 0.35
    text_weight: Weight = 0.5
    image_weight: Weight = 0.5
    table_weight: Weight = 0.5
    dynamic_fusion: bool = True
    text_compression: Literal["auto", "rules", "extractive", "redundant", "local"] = "auto"
    photo_max_edge: int | None = Field(None, ge=256, le=2400)
    photo_quality: int = Field(88, ge=1, le=100)

    @model_validator(mode="after")
    def usable_fusion(self):
        if not self.text_weight and not self.image_weight:
            raise ValueError("At least one of the text and image weights must be positive")
        return self


class UploadRef(InputModel):
    id: UUID
    caption: str = Field("", max_length=500)
    table_id: Label | None = None
    text_free_photo: bool = False


class OptimizeRequest(InputModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    context: str = Field("", max_length=250_000)
    uploads: list[UploadRef] = Field(default_factory=list, max_length=24)
    tables: list[TableInput] = Field(default_factory=list, max_length=8)
    table_queries: dict[str, TableQuery] = Field(default_factory=dict, max_length=8)
    required_modalities: set[Modality] = Field(default_factory=set)
    required_sources: dict[Modality, set[str]] = Field(default_factory=dict)
    options: Options = Field(default_factory=Options)
    model: Label | None = None
    max_output_tokens: int = Field(256, ge=1, le=2048)
    external_llm_consent: bool = False

    @model_validator(mode="after")
    def validate_sources(self):
        if not (self.context.strip() or self.uploads or self.tables):
            raise ValueError("Supply text, an upload, or an inline table")
        if len({ref.id for ref in self.uploads}) != len(self.uploads):
            raise ValueError("Each upload may be attached once")
        return self


class UploadResult(BaseModel):
    id: UUID
    filename: str
    kind: Literal["text", "image", "table", "document"]
    size: int
    preview: dict
    content_url: str | None = None


class PublicImage(BaseModel):
    image_id: str
    caption: str
    extracted_text: str
    relevance_score: float | None
    original_size_bytes: int
    optimized_size_bytes: int
    preview_url: str
    source: dict | None = None


class PublicOptimization(MultimodalOptimizationResult):
    selected_images: list[PublicImage] = Field(default_factory=list)


class OptimizationResponse(BaseModel):
    strategy: Strategy
    original_context: str
    original_images: list[dict]
    original_tables: list[dict]
    text_chunks: list[dict]
    result: PublicOptimization
    trace: dict
    warnings: list[str]
    metrics: dict
    generation: dict | None = None


class JobResponse(BaseModel):
    id: UUID
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    progress: str
    result: dict | None = None
    error: dict | None = None
