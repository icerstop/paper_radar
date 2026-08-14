"""Typed domain records independent of the persistence implementation."""

import re
from datetime import UTC, datetime
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from paper_radar.domain.enums import PublicationStatus, RunStatus

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None


def utc_now() -> datetime:
    """Return an aware timestamp in UTC."""

    return datetime.now(UTC)


def _as_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


class DomainModel(BaseModel):
    """Strict base configuration for persistent domain values."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class PaperRecord(DomainModel):
    """A normalized paper record emitted by a source adapter."""

    canonical_id: str | None = None

    title: str = Field(min_length=1)
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)

    published_at: datetime | None = None
    updated_at: datetime | None = None

    arxiv_id: str | None = None
    arxiv_version: int | None = Field(default=None, ge=1)
    doi: str | None = None
    semantic_scholar_id: str | None = None
    openalex_id: str | None = None
    acl_id: str | None = None

    source_name: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    source_url: str | None = None
    pdf_url: str | None = None

    categories: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)

    venue: str | None = None
    publication_status: PublicationStatus = PublicationStatus.UNKNOWN

    code_urls: list[str] = Field(default_factory=list)
    data_urls: list[str] = Field(default_factory=list)

    # Source-specific enrichment values.  These remain independent from the
    # canonical persistence precedence rules so adapters never silently erase
    # metadata supplied by another provider.
    external_ids: dict[str, str] = Field(default_factory=dict)
    work_type: str | None = None
    language: str | None = None
    is_open_access: bool | None = None
    open_access_status: str | None = None
    full_text_available: bool | None = None
    is_retracted: bool | None = None
    provider_updated_at: datetime | None = None
    citation_count: int | None = Field(default=None, ge=0)
    influential_citation_count: int | None = Field(default=None, ge=0)
    reference_count: int | None = Field(default=None, ge=0)
    source_metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("published_at", "updated_at", "provider_updated_at")
    @classmethod
    def aware_paper_timestamps(
        cls,
        value: datetime | None,
        info: object,
    ) -> datetime | None:
        if value is None:
            return None
        field_name = getattr(info, "field_name", "timestamp")
        return _as_utc(value, field_name=str(field_name))

    @model_validator(mode="after")
    def valid_arxiv_fields(self) -> Self:
        if self.arxiv_id is None:
            if self.arxiv_version is not None:
                raise ValueError("arxiv_version requires arxiv_id")
            return self

        if re.search(r"v\d+$", self.arxiv_id, flags=re.IGNORECASE):
            raise ValueError("arxiv_id must not include a version suffix")
        return self


class EnrichmentTarget(DomainModel):
    """Canonical paper identifiers supplied to an enrichment provider."""

    canonical_id: str = Field(min_length=1)
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    arxiv_id: str | None = None
    doi: str | None = None
    openalex_id: str | None = None
    semantic_scholar_id: str | None = None

    @model_validator(mode="after")
    def has_lookup_identifier(self) -> Self:
        if not any(
            (
                self.arxiv_id,
                self.doi,
                self.openalex_id,
                self.semantic_scholar_id,
            )
        ):
            raise ValueError("enrichment target requires at least one scholarly identifier")
        return self


class ProviderRecordRejection(DomainModel):
    """One parseable provider record rejected before reconciliation."""

    record: PaperRecord
    target_canonical_id: str = Field(min_length=1)
    requested_lookup: str = Field(min_length=1)
    conflict_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
    incoming_identifiers: dict[str, str] = Field(default_factory=dict)
    details: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def targets_the_record_canonical_id(self) -> Self:
        if self.record.canonical_id != self.target_canonical_id:
            raise ValueError("rejected record must retain its target canonical ID")
        return self


class IngestionRunResult(DomainModel):
    """Structured, aggregate outcome of one ingestion service run."""

    run_id: UUID = Field(default_factory=uuid4)
    fetched_by_source: dict[str, int] = Field(default_factory=dict)
    inserted: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)
    deduplicated: int = Field(default=0, ge=0)
    rejected: int = Field(default=0, ge=0)
    conflicts: int = Field(default=0, ge=0)
    retry_count_by_source: dict[str, int] = Field(default_factory=dict)
    source_failures: dict[str, str] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime = Field(default_factory=utc_now)
    status: RunStatus = RunStatus.SUCCESS

    @field_validator("started_at", "completed_at")
    @classmethod
    def aware_run_timestamps(cls, value: datetime, info: object) -> datetime:
        field_name = getattr(info, "field_name", "timestamp")
        return _as_utc(value, field_name=str(field_name))

    @field_validator("fetched_by_source")
    @classmethod
    def non_negative_source_counts(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not source.strip() for source in value):
            raise ValueError("source names must not be empty")
        if any(count < 0 for count in value.values()):
            raise ValueError("source fetch counts must not be negative")
        return value

    @field_validator("retry_count_by_source")
    @classmethod
    def non_negative_retry_counts(cls, value: dict[str, int]) -> dict[str, int]:
        if any(not source.strip() for source in value):
            raise ValueError("retry-count source names must not be empty")
        if any(count < 0 for count in value.values()):
            raise ValueError("retry counts must not be negative")
        return value

    @model_validator(mode="after")
    def valid_time_interval(self) -> Self:
        if self.completed_at < self.started_at:
            raise ValueError("completed_at must not be before started_at")
        return self


__all__ = [
    "DomainModel",
    "EnrichmentTarget",
    "IngestionRunResult",
    "JsonValue",
    "PaperRecord",
    "ProviderRecordRejection",
    "utc_now",
]
