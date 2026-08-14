"""Typed application configuration loaded from environment variables."""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ARXIV_CATEGORIES: tuple[str, ...] = (
    "cs.CL",
    "cs.AI",
    "cs.LG",
    "stat.ML",
    "cs.IR",
)


class Settings(BaseSettings):
    """Runtime settings.

    Field names intentionally map directly to the unprefixed names in
    ``.env.example`` (for example, ``ARXIV_PAGE_SIZE``).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="forbid",
    )

    database_url: str = "sqlite:///./data/paper_radar.db"
    log_level: str = "INFO"

    ingestion_window_days: int = Field(default=7, ge=1)

    arxiv_enabled: bool = True
    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_categories: list[str] = Field(default_factory=lambda: list(DEFAULT_ARXIV_CATEGORIES))
    arxiv_page_size: int = Field(default=100, ge=1, le=2_000)
    arxiv_request_delay_seconds: float = Field(default=3.0, ge=3.0)
    arxiv_timeout_seconds: float = Field(default=30.0, gt=0)
    arxiv_max_retries: int = Field(default=3, ge=0, le=10)
    arxiv_max_retry_after_seconds: float = Field(default=60.0, gt=0)
    arxiv_user_agent: str = "PaperRadar/0.1 (mailto:you@example.com)"

    openalex_enabled: bool = True
    openalex_base_url: str = "https://api.openalex.org"
    openalex_api_key: SecretStr | None = None
    openalex_page_size: int = Field(default=100, ge=1, le=100)
    openalex_request_delay_seconds: float = Field(default=0.1, ge=0)
    openalex_timeout_seconds: float = Field(default=30.0, gt=0)
    openalex_max_retries: int = Field(default=3, ge=0, le=10)
    openalex_max_retry_after_seconds: float = Field(default=60.0, gt=0)
    openalex_max_pages_per_query: int = Field(default=100, ge=1, le=1_000)

    semantic_scholar_enabled: bool = True
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    semantic_scholar_api_key: SecretStr | None = None
    semantic_scholar_batch_size: int = Field(default=100, ge=1, le=500)
    semantic_scholar_request_delay_seconds: float = Field(default=1.0, ge=0)
    semantic_scholar_timeout_seconds: float = Field(default=30.0, gt=0)
    semantic_scholar_max_retries: int = Field(default=3, ge=0, le=10)
    semantic_scholar_max_retry_after_seconds: float = Field(default=60.0, gt=0)

    topic_profile_path: Path | None = None
    ranking_default_limit: int = Field(default=20, ge=1, le=1_000)

    @field_validator(
        "database_url",
        "arxiv_base_url",
        "arxiv_user_agent",
        "openalex_base_url",
        "semantic_scholar_base_url",
    )
    @classmethod
    def non_empty_strings(cls, value: str) -> str:
        """Reject blank values for settings required at runtime."""

        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("log_level")
    @classmethod
    def valid_log_level(cls, value: str) -> str:
        """Normalize and validate a standard-library logging level."""

        normalized = value.strip().upper()
        if normalized not in logging.getLevelNamesMapping():
            raise ValueError(f"unknown logging level: {value!r}")
        return normalized

    @field_validator("arxiv_categories")
    @classmethod
    def valid_arxiv_categories(cls, value: list[str]) -> list[str]:
        """Normalize categories while retaining the configured order."""

        normalized = [category.strip() for category in value]
        if not normalized or any(not category for category in normalized):
            raise ValueError("at least one non-empty arXiv category is required")
        if len(normalized) != len(set(normalized)):
            raise ValueError("arXiv categories must be unique")
        return normalized


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide immutable-by-convention settings object."""

    return Settings()


__all__ = ["DEFAULT_ARXIV_CATEGORIES", "Settings", "get_settings"]
