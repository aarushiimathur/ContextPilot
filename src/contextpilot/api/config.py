from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contextpilot.core.adaptive import Strategy


DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONTEXTPILOT_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535, validation_alias=AliasChoices("CONTEXTPILOT_PORT", "PORT", "port"))
    public_mode: bool = False
    forwarded_allow_ips: str = "127.0.0.1"
    demo_code: SecretStr | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    request_timeout: float = Field(100, gt=0, le=600)
    client_requests_per_minute: int = Field(30, ge=1, le=1000)
    global_requests_per_minute: int = Field(90, ge=1, le=10000)
    text_batch_size: int = Field(32, ge=1, le=64)
    image_batch_size: int = Field(16, ge=1, le=32)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    allowed_hosts: list[str] = ["localhost", "127.0.0.1", "[::1]"]
    storage_dir: Path = Path(".contextpilot")
    benchmark_dir: Path = Path("benchmarks/results")
    upload_limit: int = Field(10 * 1024**2, gt=0)
    document_file_limit: int = Field(10 * 1024**2, gt=0)
    document_pdf_pages: int = Field(100, ge=1, le=1000)
    document_images: int = Field(24, ge=0, le=100)
    document_content_bytes: int = Field(12 * 1024**2, gt=0, le=64 * 1024**2)
    document_timeout: float = Field(75, gt=0, le=600)
    document_docx_expanded_bytes: int = Field(32 * 1024**2, gt=0, le=128 * 1024**2)
    document_ocr: bool = True
    body_limit: int = Field(12 * 1024**2, gt=0)
    storage_limit: int = Field(128 * 1024**2, gt=0)
    max_uploads: int = Field(128, ge=1, le=4096)
    upload_ttl: int = Field(3600, ge=30)
    job_ttl: int = Field(3600, ge=30)
    job_workers: int = Field(1, ge=1, le=8)
    max_jobs: int = Field(16, ge=1, le=256)
    inference_slots: int = Field(1, ge=1, le=8)
    generation_slots: int = Field(1, ge=1, le=8)
    provider: Literal["ollama", "openai-compatible", "disabled", "none", "gemini"] = "ollama"
    provider_url: str = "http://127.0.0.1:11434"
    provider_key: SecretStr | None = None
    provider_models: list[str] = ["gemma3:4b"]
    provider_timeout: float = Field(300, gt=0, le=3600)
    model_window: int = Field(8192, ge=256)
    vision_tokens: int = Field(320, ge=0)
    visual_provider: bool = True
    encoder_model: str = "sentence-transformers/multi-qa-distilbert-cos-v1"
    enable_ocr: bool = False
    default_strategy: Strategy = "automatic"
    default_token_budget: int = Field(512, ge=1, le=32768)
    default_image_count: int = Field(4, ge=0, le=12)
    default_image_bytes: int = Field(10 * 1024**2, ge=0, le=32 * 1024**2)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("cors_origins")
    @classmethod
    def restrict_origins(cls, origins):
        if any("*" in origin or not origin.startswith(("http://", "https://")) for origin in origins):
            raise ValueError("Set explicit HTTP or HTTPS origins")
        return origins

    @model_validator(mode="after")
    def validate_limits(self):
        if self.provider in {"ollama", "openai-compatible"} and (
            not self.provider_models or not self.provider_url.startswith(("http://", "https://"))
        ):
            raise ValueError("Configure an HTTP provider URL and at least one model")
        if self.storage_limit < self.upload_limit or self.body_limit < self.upload_limit:
            raise ValueError("Storage and request limits must cover one file")
        if self.public_mode:
            if self.provider not in {"disabled", "none", "gemini"}:
                raise ValueError("Public mode supports optimization only or Gemini")
            if not self.allowed_hosts or any("*" in host for host in self.allowed_hosts):
                raise ValueError("Configure explicit API hosts")
            for origin in self.cors_origins:
                parsed = urlsplit(origin)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.path or parsed.query or parsed.fragment:
                    raise ValueError("Public mode requires explicit HTTPS origins")
        return self
