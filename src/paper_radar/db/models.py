from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from paper_radar.db.base import Base
from paper_radar.db.types import UTCDateTime
from paper_radar.domain.enums import IdentifierNamespace, PaperStatus, PublicationStatus


def _enum_values(
    enum_type: type[IdentifierNamespace | PaperStatus | PublicationStatus],
) -> list[str]:
    return [member.value for member in enum_type]


class Paper(Base):
    """Canonical paper metadata assembled from one or more source observations."""

    __tablename__ = "papers"
    __table_args__ = (
        CheckConstraint(
            "length(trim(canonical_key)) > 0", name="ck_papers_canonical_key_not_blank"
        ),
        CheckConstraint("length(trim(title)) > 0", name="ck_papers_title_not_blank"),
        UniqueConstraint("canonical_key", name="uq_papers_canonical_key"),
        Index("ix_papers_normalized_title", "normalized_title"),
        Index("ix_papers_status", "status"),
        Index("ix_papers_last_seen_at", "last_seen_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    canonical_key: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    categories: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    topics: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    published_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    venue: Mapped[str | None] = mapped_column(String(512), nullable=True)
    publication_status: Mapped[PublicationStatus] = mapped_column(
        Enum(
            PublicationStatus,
            values_callable=_enum_values,
            name="publication_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        default=PublicationStatus.UNKNOWN,
        server_default=PublicationStatus.UNKNOWN.value,
    )
    status: Mapped[PaperStatus] = mapped_column(
        Enum(
            PaperStatus,
            values_callable=_enum_values,
            name="paper_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        default=PaperStatus.DISCOVERED,
        server_default=PaperStatus.DISCOVERED.value,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, server_default=text("CURRENT_TIMESTAMP")
    )

    identifiers: Mapped[list[PaperIdentifier]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", passive_deletes=True
    )
    sources: Mapped[list[PaperSource]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", passive_deletes=True
    )
    authors: Mapped[list[PaperAuthor]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PaperAuthor.position",
    )
    provider_observations: Mapped[list[ProviderObservation]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", passive_deletes=True
    )
    citation_observations: Mapped[list[CitationObservation]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", passive_deletes=True
    )
    scores: Mapped[list[PaperScore]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", passive_deletes=True
    )


class PaperIdentifier(Base):
    """A deterministic external identifier mapped to one canonical paper."""

    __tablename__ = "paper_identifiers"
    __table_args__ = (
        CheckConstraint("length(trim(value)) > 0", name="ck_paper_identifiers_value_not_blank"),
        UniqueConstraint("namespace", "value", name="uq_paper_identifiers_namespace_value"),
        Index("ix_paper_identifiers_paper_id", "paper_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_paper_identifiers_paper_id"),
        nullable=False,
    )
    namespace: Mapped[IdentifierNamespace] = mapped_column(
        Enum(
            IdentifierNamespace,
            values_callable=_enum_values,
            name="identifier_namespace",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
    )
    value: Mapped[str] = mapped_column(String(512), nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="identifiers")


class PaperSource(Base):
    """Latest accepted observation for a paper from a particular source."""

    __tablename__ = "paper_sources"
    __table_args__ = (
        CheckConstraint(
            "length(trim(source_name)) > 0", name="ck_paper_sources_source_name_not_blank"
        ),
        CheckConstraint(
            "length(trim(source_record_id)) > 0",
            name="ck_paper_sources_source_record_id_not_blank",
        ),
        CheckConstraint(
            "source_version IS NULL OR source_version >= 1",
            name="ck_paper_sources_source_version_positive",
        ),
        UniqueConstraint("source_name", "source_record_id", name="uq_paper_sources_source_record"),
        Index("ix_paper_sources_paper_id", "paper_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_paper_sources_paper_id"),
        nullable=False,
    )
    source_name: Mapped[str] = mapped_column(String(64), nullable=False)
    source_record_id: Mapped[str] = mapped_column(String(512), nullable=False)
    source_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="sources")
    provider_observations: Mapped[list[ProviderObservation]] = relationship(
        back_populates="paper_source", cascade="all, delete-orphan", passive_deletes=True
    )
    citation_observations: Mapped[list[CitationObservation]] = relationship(
        back_populates="paper_source", cascade="all, delete-orphan", passive_deletes=True
    )


class PaperAuthor(Base):
    """An author name in source order; global author disambiguation is out of scope."""

    __tablename__ = "paper_authors"
    __table_args__ = (
        CheckConstraint("position >= 0", name="ck_paper_authors_position_nonnegative"),
        CheckConstraint("length(trim(name)) > 0", name="ck_paper_authors_name_not_blank"),
        UniqueConstraint("paper_id", "position", name="uq_paper_authors_paper_position"),
        Index("ix_paper_authors_paper_id", "paper_id"),
        Index("ix_paper_authors_normalized_name", "normalized_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_paper_authors_paper_id"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(512), nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="authors")


class IngestionRun(Base):
    """Durable aggregate outcome for one multi-source ingestion invocation."""

    __tablename__ = "ingestion_runs"
    __table_args__ = (
        CheckConstraint("since_at < until_at", name="ck_ingestion_runs_valid_window"),
        CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_ingestion_runs_completion_order",
        ),
        CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'PARTIAL_SUCCESS', 'FAILED')",
            name="ck_ingestion_runs_status",
        ),
        CheckConstraint(
            "inserted_count >= 0 AND updated_count >= 0 AND deduplicated_count >= 0 "
            "AND rejected_count >= 0 AND conflict_count >= 0",
            name="ck_ingestion_runs_counts_nonnegative",
        ),
        Index("ix_ingestion_runs_started_at", "started_at"),
        Index("ix_ingestion_runs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    since_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    until_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="RUNNING", server_default="RUNNING"
    )
    inserted_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    updated_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    deduplicated_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    rejected_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    conflict_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    source_results: Mapped[list[SourceRunResult]] = relationship(
        back_populates="ingestion_run", cascade="all, delete-orphan", passive_deletes=True
    )


class SourceRunResult(Base):
    """Provider-level diagnostics and counters for an ingestion run."""

    __tablename__ = "source_run_results"
    __table_args__ = (
        CheckConstraint(
            "length(trim(source_name)) > 0", name="ck_source_run_results_source_name_not_blank"
        ),
        CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_source_run_results_completion_order",
        ),
        CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'PARTIAL_SUCCESS', 'FAILED', 'RATE_LIMITED')",
            name="ck_source_run_results_status",
        ),
        CheckConstraint(
            "fetched_count >= 0 AND inserted_count >= 0 AND updated_count >= 0 "
            "AND deduplicated_count >= 0 AND rejected_count >= 0 "
            "AND conflict_count >= 0 AND retry_count >= 0",
            name="ck_source_run_results_counts_nonnegative",
        ),
        CheckConstraint(
            "http_status IS NULL OR (http_status >= 100 AND http_status <= 599)",
            name="ck_source_run_results_http_status",
        ),
        CheckConstraint(
            "retry_after_seconds IS NULL OR retry_after_seconds >= 0",
            name="ck_source_run_results_retry_after_nonnegative",
        ),
        UniqueConstraint(
            "ingestion_run_id", "source_name", name="uq_source_run_results_run_source"
        ),
        Index("ix_source_run_results_ingestion_run_id", "ingestion_run_id"),
        Index("ix_source_run_results_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ingestion_run_id: Mapped[str] = mapped_column(
        ForeignKey(
            "ingestion_runs.id", ondelete="CASCADE", name="fk_source_run_results_ingestion_run_id"
        ),
        nullable=False,
    )
    source_name: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="RUNNING", server_default="RUNNING"
    )
    fetched_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    inserted_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    updated_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    deduplicated_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    rejected_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    conflict_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    error_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retry_after_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    diagnostics: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )

    ingestion_run: Mapped[IngestionRun] = relationship(back_populates="source_results")
    provider_observations: Mapped[list[ProviderObservation]] = relationship(
        back_populates="source_run_result", passive_deletes=True
    )
    citation_observations: Mapped[list[CitationObservation]] = relationship(
        back_populates="source_run_result", passive_deletes=True
    )
    conflicts: Mapped[list[ReconciliationConflict]] = relationship(
        back_populates="source_run_result", passive_deletes=True
    )


class ProviderObservation(Base):
    """A deduplicated source-specific bibliographic metadata snapshot."""

    __tablename__ = "provider_observations"
    __table_args__ = (
        CheckConstraint(
            "length(trim(payload_hash)) > 0",
            name="ck_provider_observations_payload_hash_not_blank",
        ),
        CheckConstraint(
            "last_observed_at >= first_observed_at",
            name="ck_provider_observations_observed_order",
        ),
        UniqueConstraint(
            "paper_source_id",
            "payload_hash",
            name="uq_provider_observations_source_payload_hash",
        ),
        Index("ix_provider_observations_paper_id", "paper_id"),
        Index(
            "ix_provider_observations_source_last_observed", "paper_source_id", "last_observed_at"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_provider_observations_paper_id"),
        nullable=False,
    )
    paper_source_id: Mapped[int] = mapped_column(
        ForeignKey(
            "paper_sources.id",
            ondelete="CASCADE",
            name="fk_provider_observations_paper_source_id",
        ),
        nullable=False,
    )
    source_run_result_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "source_run_results.id",
            ondelete="SET NULL",
            name="fk_provider_observations_source_run_result_id",
        ),
        nullable=True,
    )
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    normalized_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    authors: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    categories: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    topics: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    published_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    provider_updated_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    venue: Mapped[str | None] = mapped_column(String(512), nullable=True)
    doi: Mapped[str | None] = mapped_column(String(512), nullable=True)
    publication_status: Mapped[PublicationStatus] = mapped_column(
        Enum(
            PublicationStatus,
            values_callable=_enum_values,
            name="provider_observation_publication_status",
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
        ),
        nullable=False,
        default=PublicationStatus.UNKNOWN,
        server_default=PublicationStatus.UNKNOWN.value,
    )
    external_ids: Mapped[dict[str, str]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    work_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    open_access_metadata: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    fulltext_metadata: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    retraction_metadata: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    source_metadata: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    reconciliation_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reconciliation_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    first_observed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    last_observed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="provider_observations")
    paper_source: Mapped[PaperSource] = relationship(back_populates="provider_observations")
    source_run_result: Mapped[SourceRunResult | None] = relationship(
        back_populates="provider_observations"
    )


class CitationObservation(Base):
    """A time-sensitive citation/reference count observation from one provider."""

    __tablename__ = "citation_observations"
    __table_args__ = (
        CheckConstraint(
            "citation_count IS NULL OR citation_count >= 0",
            name="ck_citation_observations_citation_count_nonnegative",
        ),
        CheckConstraint(
            "influential_citation_count IS NULL OR influential_citation_count >= 0",
            name="ck_citation_observations_influential_count_nonnegative",
        ),
        CheckConstraint(
            "reference_count IS NULL OR reference_count >= 0",
            name="ck_citation_observations_reference_count_nonnegative",
        ),
        CheckConstraint(
            "citation_count IS NOT NULL OR influential_citation_count IS NOT NULL "
            "OR reference_count IS NOT NULL",
            name="ck_citation_observations_has_count",
        ),
        CheckConstraint(
            "length(trim(payload_hash)) > 0",
            name="ck_citation_observations_payload_hash_not_blank",
        ),
        UniqueConstraint(
            "paper_source_id",
            "payload_hash",
            name="uq_citation_observations_source_payload_hash",
        ),
        Index("ix_citation_observations_paper_observed_at", "paper_id", "observed_at"),
        Index("ix_citation_observations_source_observed_at", "paper_source_id", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_citation_observations_paper_id"),
        nullable=False,
    )
    paper_source_id: Mapped[int] = mapped_column(
        ForeignKey(
            "paper_sources.id",
            ondelete="CASCADE",
            name="fk_citation_observations_paper_source_id",
        ),
        nullable=False,
    )
    source_run_result_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "source_run_results.id",
            ondelete="SET NULL",
            name="fk_citation_observations_source_run_result_id",
        ),
        nullable=True,
    )
    citation_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    influential_citation_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reference_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="citation_observations")
    paper_source: Mapped[PaperSource] = relationship(back_populates="citation_observations")
    source_run_result: Mapped[SourceRunResult | None] = relationship(
        back_populates="citation_observations"
    )


class ReconciliationConflict(Base):
    """A durable, occurrence-counted rejection or reconciliation ambiguity."""

    __tablename__ = "reconciliation_conflicts"
    __table_args__ = (
        CheckConstraint(
            "length(trim(source_name)) > 0",
            name="ck_reconciliation_conflicts_source_name_not_blank",
        ),
        CheckConstraint(
            "length(trim(source_record_id)) > 0",
            name="ck_reconciliation_conflicts_source_record_id_not_blank",
        ),
        CheckConstraint(
            "length(trim(conflict_type)) > 0",
            name="ck_reconciliation_conflicts_type_not_blank",
        ),
        CheckConstraint(
            "length(trim(fingerprint)) > 0",
            name="ck_reconciliation_conflicts_fingerprint_not_blank",
        ),
        CheckConstraint(
            "status IN ('OPEN', 'RESOLVED', 'REJECTED', 'IGNORED')",
            name="ck_reconciliation_conflicts_status",
        ),
        CheckConstraint(
            "last_seen_at >= first_seen_at",
            name="ck_reconciliation_conflicts_seen_order",
        ),
        CheckConstraint(
            "occurrence_count >= 1",
            name="ck_reconciliation_conflicts_occurrence_positive",
        ),
        UniqueConstraint("fingerprint", name="uq_reconciliation_conflicts_fingerprint"),
        Index("ix_reconciliation_conflicts_source_record", "source_name", "source_record_id"),
        Index("ix_reconciliation_conflicts_status_last_seen", "status", "last_seen_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_run_result_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "source_run_results.id",
            ondelete="SET NULL",
            name="fk_reconciliation_conflicts_source_run_result_id",
        ),
        nullable=True,
    )
    source_name: Mapped[str] = mapped_column(String(64), nullable=False)
    source_record_id: Mapped[str] = mapped_column(String(512), nullable=False)
    conflict_type: Mapped[str] = mapped_column(String(64), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    incoming_identifiers: Mapped[dict[str, str]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    incoming_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    incoming_authors: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    candidate_paper_ids: Mapped[list[int]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    details: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="OPEN", server_default="OPEN"
    )
    first_seen_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    occurrence_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    source_run_result: Mapped[SourceRunResult | None] = relationship(back_populates="conflicts")


class RankingRun(Base):
    """Immutable configuration and diagnostics for one deterministic ranking run."""

    __tablename__ = "ranking_runs"
    __table_args__ = (
        CheckConstraint(
            "length(trim(profile_name)) > 0", name="ck_ranking_runs_profile_name_not_blank"
        ),
        CheckConstraint(
            "length(trim(profile_version)) > 0",
            name="ck_ranking_runs_profile_version_not_blank",
        ),
        CheckConstraint(
            "length(trim(algorithm_version)) > 0",
            name="ck_ranking_runs_algorithm_version_not_blank",
        ),
        CheckConstraint(
            "length(trim(config_hash)) > 0", name="ck_ranking_runs_config_hash_not_blank"
        ),
        CheckConstraint("window_start < window_end", name="ck_ranking_runs_valid_window"),
        CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_ranking_runs_completion_order",
        ),
        CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'FAILED')", name="ck_ranking_runs_status"
        ),
        CheckConstraint(
            "eligible_count >= 0 AND scored_count >= 0",
            name="ck_ranking_runs_counts_nonnegative",
        ),
        Index("ix_ranking_runs_profile_started", "profile_name", "profile_version", "started_at"),
        Index("ix_ranking_runs_status", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    profile_name: Mapped[str] = mapped_column(String(128), nullable=False)
    profile_version: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(64), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    window_start: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="RUNNING", server_default="RUNNING"
    )
    eligible_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    scored_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    error_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    scores: Mapped[list[PaperScore]] = relationship(
        back_populates="ranking_run", cascade="all, delete-orphan", passive_deletes=True
    )


class PaperScore(Base):
    """An explainable paper score retained as part of an immutable ranking run."""

    __tablename__ = "paper_scores"
    __table_args__ = (
        CheckConstraint(
            "length(trim(score_type)) > 0", name="ck_paper_scores_score_type_not_blank"
        ),
        CheckConstraint(
            "score_value >= 0 AND score_value <= 100", name="ck_paper_scores_value_range"
        ),
        CheckConstraint(
            "length(trim(input_hash)) > 0", name="ck_paper_scores_input_hash_not_blank"
        ),
        UniqueConstraint(
            "ranking_run_id",
            "paper_id",
            "score_type",
            name="uq_paper_scores_run_paper_type",
        ),
        Index("ix_paper_scores_paper_type_created", "paper_id", "score_type", "created_at"),
        Index("ix_paper_scores_run_value", "ranking_run_id", "score_value"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ranking_run_id: Mapped[str] = mapped_column(
        ForeignKey("ranking_runs.id", ondelete="CASCADE", name="fk_paper_scores_ranking_run_id"),
        nullable=False,
    )
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE", name="fk_paper_scores_paper_id"),
        nullable=False,
    )
    score_type: Mapped[str] = mapped_column(String(64), nullable=False)
    score_value: Mapped[float] = mapped_column(Float, nullable=False)
    reasons: Mapped[list[dict[str, object]]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    features: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    ranking_run: Mapped[RankingRun] = relationship(back_populates="scores")
    paper: Mapped[Paper] = relationship(back_populates="scores")
