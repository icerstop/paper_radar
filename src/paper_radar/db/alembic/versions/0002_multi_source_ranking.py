"""Add multi-source provenance, diagnostics, and ranking history.

Revision ID: 0002_multi_source_ranking
Revises: 0001_initial_schema
Create Date: 2026-08-14
"""

from collections.abc import Sequence
from hashlib import sha256

import sqlalchemy as sa
from alembic import op

from paper_radar.db.types import UTCDateTime

revision: str = "0002_multi_source_ranking"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PUBLICATION_STATUSES = ("UNKNOWN", "PREPRINT", "PUBLISHED", "RETRACTED")


def _backfill_provider_observations() -> None:
    """Preserve Milestone B source state as the first provider observation."""
    connection = op.get_bind()
    metadata = sa.MetaData()
    papers = sa.Table("papers", metadata, autoload_with=connection)
    paper_sources = sa.Table("paper_sources", metadata, autoload_with=connection)
    paper_authors = sa.Table("paper_authors", metadata, autoload_with=connection)
    paper_identifiers = sa.Table("paper_identifiers", metadata, autoload_with=connection)
    provider_observations = sa.Table("provider_observations", metadata, autoload_with=connection)

    authors_by_paper: dict[int, list[str]] = {}
    author_rows = connection.execute(
        sa.select(
            paper_authors.c.paper_id,
            paper_authors.c.name,
        ).order_by(paper_authors.c.paper_id, paper_authors.c.position)
    )
    for row in author_rows:
        authors_by_paper.setdefault(row.paper_id, []).append(row.name)

    identifiers_by_paper: dict[int, dict[str, str]] = {}
    identifier_rows = connection.execute(
        sa.select(
            paper_identifiers.c.paper_id,
            paper_identifiers.c.namespace,
            paper_identifiers.c.value,
        ).order_by(paper_identifiers.c.paper_id, paper_identifiers.c.id)
    )
    for row in identifier_rows:
        identifiers_by_paper.setdefault(row.paper_id, {})[row.namespace] = row.value

    source_rows = connection.execute(
        sa.select(
            paper_sources.c.id.label("paper_source_id"),
            paper_sources.c.paper_id,
            paper_sources.c.source_name,
            paper_sources.c.source_record_id,
            paper_sources.c.source_version,
            paper_sources.c.source_url,
            paper_sources.c.pdf_url,
            paper_sources.c.published_at.label("source_published_at"),
            paper_sources.c.updated_at.label("source_updated_at"),
            paper_sources.c.first_seen_at,
            paper_sources.c.last_seen_at,
            papers.c.title,
            papers.c.normalized_title,
            papers.c.abstract,
            papers.c.categories,
            papers.c.topics,
            papers.c.published_at.label("canonical_published_at"),
            papers.c.updated_at.label("canonical_updated_at"),
            papers.c.venue,
            papers.c.publication_status,
        )
        .join(papers, papers.c.id == paper_sources.c.paper_id)
        .order_by(paper_sources.c.id)
    )

    backfill_rows: list[dict[str, object]] = []
    for row in source_rows:
        external_ids = dict(identifiers_by_paper.get(row.paper_id, {}))
        external_ids.setdefault(row.source_name, row.source_record_id)
        backfill_rows.append(
            {
                "paper_id": row.paper_id,
                "paper_source_id": row.paper_source_id,
                "payload_hash": sha256(
                    f"milestone_b_backfill:{row.paper_source_id}".encode()
                ).hexdigest(),
                "title": row.title,
                "normalized_title": row.normalized_title,
                "abstract": row.abstract,
                "authors": authors_by_paper.get(row.paper_id, []),
                "categories": row.categories,
                "topics": row.topics,
                "published_at": row.source_published_at or row.canonical_published_at,
                "updated_at": row.source_updated_at or row.canonical_updated_at,
                "provider_updated_at": row.source_updated_at,
                "venue": row.venue,
                "doi": external_ids.get("doi"),
                "publication_status": row.publication_status,
                "external_ids": external_ids,
                "source_url": row.source_url,
                "pdf_url": row.pdf_url,
                "source_metadata": {
                    "source_record_id": row.source_record_id,
                    "source_version": row.source_version,
                },
                "reconciliation_method": "milestone_b_backfill",
                "reconciliation_version": "1",
                "first_observed_at": row.first_seen_at,
                "last_observed_at": row.last_seen_at,
            }
        )

    if backfill_rows:
        connection.execute(provider_observations.insert(), backfill_rows)


def _collapse_paper_sources_for_milestone_b() -> None:
    """Collapse source multiplicity that the Milestone B schema cannot represent.

    Milestone C permits multiple records from one provider to map to a canonical
    paper.  A downgrade is necessarily lossy because Milestone B enforced one
    row per ``(paper_id, source_name)``; retain the most recently observed row
    deterministically before restoring that old constraint.
    """

    op.execute(
        sa.text(
            """
            DELETE FROM paper_sources
            WHERE id IN (
                SELECT id
                FROM (
                    SELECT
                        id,
                        row_number() OVER (
                            PARTITION BY paper_id, source_name
                            ORDER BY last_seen_at DESC, id DESC
                        ) AS source_rank
                    FROM paper_sources
                ) AS ranked_sources
                WHERE source_rank > 1
            )
            """
        )
    )


def upgrade() -> None:
    op.add_column(
        "papers",
        sa.Column("topics", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
    )
    with op.batch_alter_table("paper_sources") as batch_op:
        batch_op.drop_constraint("uq_paper_sources_paper_source", type_="unique")

    op.create_table(
        "ingestion_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("since_at", UTCDateTime(), nullable=False),
        sa.Column("until_at", UTCDateTime(), nullable=False),
        sa.Column("started_at", UTCDateTime(), nullable=False),
        sa.Column("completed_at", UTCDateTime(), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="RUNNING", nullable=False),
        sa.Column("inserted_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("updated_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("deduplicated_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("rejected_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("conflict_count", sa.Integer(), server_default="0", nullable=False),
        sa.CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_ingestion_runs_completion_order",
        ),
        sa.CheckConstraint(
            "inserted_count >= 0 AND updated_count >= 0 AND deduplicated_count >= 0 "
            "AND rejected_count >= 0 AND conflict_count >= 0",
            name="ck_ingestion_runs_counts_nonnegative",
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'PARTIAL_SUCCESS', 'FAILED')",
            name="ck_ingestion_runs_status",
        ),
        sa.CheckConstraint("since_at < until_at", name="ck_ingestion_runs_valid_window"),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_runs"),
    )
    op.create_index("ix_ingestion_runs_started_at", "ingestion_runs", ["started_at"])
    op.create_index("ix_ingestion_runs_status", "ingestion_runs", ["status"])

    op.create_table(
        "source_run_results",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ingestion_run_id", sa.String(length=36), nullable=False),
        sa.Column("source_name", sa.String(length=64), nullable=False),
        sa.Column("started_at", UTCDateTime(), nullable=False),
        sa.Column("completed_at", UTCDateTime(), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="RUNNING", nullable=False),
        sa.Column("fetched_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("inserted_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("updated_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("deduplicated_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("rejected_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("conflict_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("retry_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("retry_after_seconds", sa.Float(), nullable=True),
        sa.Column("diagnostics", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_source_run_results_completion_order",
        ),
        sa.CheckConstraint(
            "fetched_count >= 0 AND inserted_count >= 0 AND updated_count >= 0 "
            "AND deduplicated_count >= 0 AND rejected_count >= 0 "
            "AND conflict_count >= 0 AND retry_count >= 0",
            name="ck_source_run_results_counts_nonnegative",
        ),
        sa.CheckConstraint(
            "http_status IS NULL OR (http_status >= 100 AND http_status <= 599)",
            name="ck_source_run_results_http_status",
        ),
        sa.CheckConstraint(
            "retry_after_seconds IS NULL OR retry_after_seconds >= 0",
            name="ck_source_run_results_retry_after_nonnegative",
        ),
        sa.CheckConstraint(
            "length(trim(source_name)) > 0",
            name="ck_source_run_results_source_name_not_blank",
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'PARTIAL_SUCCESS', 'FAILED', 'RATE_LIMITED')",
            name="ck_source_run_results_status",
        ),
        sa.ForeignKeyConstraint(
            ["ingestion_run_id"],
            ["ingestion_runs.id"],
            name="fk_source_run_results_ingestion_run_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_source_run_results"),
        sa.UniqueConstraint(
            "ingestion_run_id", "source_name", name="uq_source_run_results_run_source"
        ),
    )
    op.create_index(
        "ix_source_run_results_ingestion_run_id", "source_run_results", ["ingestion_run_id"]
    )
    op.create_index("ix_source_run_results_status", "source_run_results", ["status"])

    op.create_table(
        "ranking_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("profile_name", sa.String(length=128), nullable=False),
        sa.Column("profile_version", sa.String(length=64), nullable=False),
        sa.Column("algorithm_version", sa.String(length=64), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("window_start", UTCDateTime(), nullable=False),
        sa.Column("window_end", UTCDateTime(), nullable=False),
        sa.Column("started_at", UTCDateTime(), nullable=False),
        sa.Column("completed_at", UTCDateTime(), nullable=True),
        sa.Column("status", sa.String(length=32), server_default="RUNNING", nullable=False),
        sa.Column("eligible_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("scored_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error_type", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "length(trim(algorithm_version)) > 0",
            name="ck_ranking_runs_algorithm_version_not_blank",
        ),
        sa.CheckConstraint(
            "completed_at IS NULL OR completed_at >= started_at",
            name="ck_ranking_runs_completion_order",
        ),
        sa.CheckConstraint(
            "length(trim(config_hash)) > 0", name="ck_ranking_runs_config_hash_not_blank"
        ),
        sa.CheckConstraint(
            "eligible_count >= 0 AND scored_count >= 0",
            name="ck_ranking_runs_counts_nonnegative",
        ),
        sa.CheckConstraint(
            "length(trim(profile_name)) > 0", name="ck_ranking_runs_profile_name_not_blank"
        ),
        sa.CheckConstraint(
            "length(trim(profile_version)) > 0",
            name="ck_ranking_runs_profile_version_not_blank",
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING', 'SUCCESS', 'FAILED')", name="ck_ranking_runs_status"
        ),
        sa.CheckConstraint("window_start < window_end", name="ck_ranking_runs_valid_window"),
        sa.PrimaryKeyConstraint("id", name="pk_ranking_runs"),
    )
    op.create_index(
        "ix_ranking_runs_profile_started",
        "ranking_runs",
        ["profile_name", "profile_version", "started_at"],
    )
    op.create_index("ix_ranking_runs_status", "ranking_runs", ["status"])

    provider_publication_status = sa.Enum(
        *PUBLICATION_STATUSES,
        name="provider_observation_publication_status",
        native_enum=False,
        create_constraint=True,
    )
    op.create_table(
        "provider_observations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("paper_source_id", sa.Integer(), nullable=False),
        sa.Column("source_run_result_id", sa.Integer(), nullable=True),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("normalized_title", sa.Text(), nullable=True),
        sa.Column("abstract", sa.Text(), nullable=True),
        sa.Column("authors", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("categories", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("topics", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("published_at", UTCDateTime(), nullable=True),
        sa.Column("updated_at", UTCDateTime(), nullable=True),
        sa.Column("provider_updated_at", UTCDateTime(), nullable=True),
        sa.Column("venue", sa.String(length=512), nullable=True),
        sa.Column("doi", sa.String(length=512), nullable=True),
        sa.Column(
            "publication_status",
            provider_publication_status,
            server_default="UNKNOWN",
            nullable=False,
        ),
        sa.Column("external_ids", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("pdf_url", sa.Text(), nullable=True),
        sa.Column("work_type", sa.String(length=128), nullable=True),
        sa.Column("language", sa.String(length=32), nullable=True),
        sa.Column(
            "open_access_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("fulltext_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("retraction_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("source_metadata", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("reconciliation_method", sa.String(length=64), nullable=True),
        sa.Column("reconciliation_version", sa.String(length=64), nullable=True),
        sa.Column("first_observed_at", UTCDateTime(), nullable=False),
        sa.Column("last_observed_at", UTCDateTime(), nullable=False),
        sa.CheckConstraint(
            "last_observed_at >= first_observed_at",
            name="ck_provider_observations_observed_order",
        ),
        sa.CheckConstraint(
            "length(trim(payload_hash)) > 0",
            name="ck_provider_observations_payload_hash_not_blank",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name="fk_provider_observations_paper_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["paper_source_id"],
            ["paper_sources.id"],
            name="fk_provider_observations_paper_source_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_run_result_id"],
            ["source_run_results.id"],
            name="fk_provider_observations_source_run_result_id",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_provider_observations"),
        sa.UniqueConstraint(
            "paper_source_id",
            "payload_hash",
            name="uq_provider_observations_source_payload_hash",
        ),
    )
    op.create_index("ix_provider_observations_paper_id", "provider_observations", ["paper_id"])
    op.create_index(
        "ix_provider_observations_source_last_observed",
        "provider_observations",
        ["paper_source_id", "last_observed_at"],
    )
    _backfill_provider_observations()

    op.create_table(
        "citation_observations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("paper_source_id", sa.Integer(), nullable=False),
        sa.Column("source_run_result_id", sa.Integer(), nullable=True),
        sa.Column("citation_count", sa.Integer(), nullable=True),
        sa.Column("influential_citation_count", sa.Integer(), nullable=True),
        sa.Column("reference_count", sa.Integer(), nullable=True),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("observed_at", UTCDateTime(), nullable=False),
        sa.CheckConstraint(
            "citation_count IS NULL OR citation_count >= 0",
            name="ck_citation_observations_citation_count_nonnegative",
        ),
        sa.CheckConstraint(
            "citation_count IS NOT NULL OR influential_citation_count IS NOT NULL "
            "OR reference_count IS NOT NULL",
            name="ck_citation_observations_has_count",
        ),
        sa.CheckConstraint(
            "influential_citation_count IS NULL OR influential_citation_count >= 0",
            name="ck_citation_observations_influential_count_nonnegative",
        ),
        sa.CheckConstraint(
            "length(trim(payload_hash)) > 0",
            name="ck_citation_observations_payload_hash_not_blank",
        ),
        sa.CheckConstraint(
            "reference_count IS NULL OR reference_count >= 0",
            name="ck_citation_observations_reference_count_nonnegative",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name="fk_citation_observations_paper_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["paper_source_id"],
            ["paper_sources.id"],
            name="fk_citation_observations_paper_source_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_run_result_id"],
            ["source_run_results.id"],
            name="fk_citation_observations_source_run_result_id",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_citation_observations"),
        sa.UniqueConstraint(
            "paper_source_id",
            "payload_hash",
            name="uq_citation_observations_source_payload_hash",
        ),
    )
    op.create_index(
        "ix_citation_observations_paper_observed_at",
        "citation_observations",
        ["paper_id", "observed_at"],
    )
    op.create_index(
        "ix_citation_observations_source_observed_at",
        "citation_observations",
        ["paper_source_id", "observed_at"],
    )

    op.create_table(
        "reconciliation_conflicts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_run_result_id", sa.Integer(), nullable=True),
        sa.Column("source_name", sa.String(length=64), nullable=False),
        sa.Column("source_record_id", sa.String(length=512), nullable=False),
        sa.Column("conflict_type", sa.String(length=64), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column(
            "incoming_identifiers", sa.JSON(), server_default=sa.text("'{}'"), nullable=False
        ),
        sa.Column("incoming_title", sa.Text(), nullable=True),
        sa.Column("incoming_authors", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("candidate_paper_ids", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("details", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("status", sa.String(length=32), server_default="OPEN", nullable=False),
        sa.Column("first_seen_at", UTCDateTime(), nullable=False),
        sa.Column("last_seen_at", UTCDateTime(), nullable=False),
        sa.Column("occurrence_count", sa.Integer(), server_default="1", nullable=False),
        sa.Column("resolution_note", sa.Text(), nullable=True),
        sa.Column("resolved_at", UTCDateTime(), nullable=True),
        sa.CheckConstraint(
            "length(trim(fingerprint)) > 0",
            name="ck_reconciliation_conflicts_fingerprint_not_blank",
        ),
        sa.CheckConstraint(
            "last_seen_at >= first_seen_at",
            name="ck_reconciliation_conflicts_seen_order",
        ),
        sa.CheckConstraint(
            "length(trim(source_name)) > 0",
            name="ck_reconciliation_conflicts_source_name_not_blank",
        ),
        sa.CheckConstraint(
            "length(trim(source_record_id)) > 0",
            name="ck_reconciliation_conflicts_source_record_id_not_blank",
        ),
        sa.CheckConstraint(
            "status IN ('OPEN', 'RESOLVED', 'REJECTED', 'IGNORED')",
            name="ck_reconciliation_conflicts_status",
        ),
        sa.CheckConstraint(
            "length(trim(conflict_type)) > 0",
            name="ck_reconciliation_conflicts_type_not_blank",
        ),
        sa.CheckConstraint(
            "occurrence_count >= 1",
            name="ck_reconciliation_conflicts_occurrence_positive",
        ),
        sa.ForeignKeyConstraint(
            ["source_run_result_id"],
            ["source_run_results.id"],
            name="fk_reconciliation_conflicts_source_run_result_id",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_reconciliation_conflicts"),
        sa.UniqueConstraint("fingerprint", name="uq_reconciliation_conflicts_fingerprint"),
    )
    op.create_index(
        "ix_reconciliation_conflicts_source_record",
        "reconciliation_conflicts",
        ["source_name", "source_record_id"],
    )
    op.create_index(
        "ix_reconciliation_conflicts_status_last_seen",
        "reconciliation_conflicts",
        ["status", "last_seen_at"],
    )

    op.create_table(
        "paper_scores",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ranking_run_id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("score_type", sa.String(length=64), nullable=False),
        sa.Column("score_value", sa.Float(), nullable=False),
        sa.Column("reasons", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("features", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", UTCDateTime(), nullable=False),
        sa.CheckConstraint(
            "length(trim(input_hash)) > 0", name="ck_paper_scores_input_hash_not_blank"
        ),
        sa.CheckConstraint(
            "length(trim(score_type)) > 0", name="ck_paper_scores_score_type_not_blank"
        ),
        sa.CheckConstraint(
            "score_value >= 0 AND score_value <= 100", name="ck_paper_scores_value_range"
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name="fk_paper_scores_paper_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ranking_run_id"],
            ["ranking_runs.id"],
            name="fk_paper_scores_ranking_run_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_paper_scores"),
        sa.UniqueConstraint(
            "ranking_run_id", "paper_id", "score_type", name="uq_paper_scores_run_paper_type"
        ),
    )
    op.create_index(
        "ix_paper_scores_paper_type_created",
        "paper_scores",
        ["paper_id", "score_type", "created_at"],
    )
    op.create_index("ix_paper_scores_run_value", "paper_scores", ["ranking_run_id", "score_value"])


def downgrade() -> None:
    _collapse_paper_sources_for_milestone_b()
    op.drop_index("ix_paper_scores_run_value", table_name="paper_scores")
    op.drop_index("ix_paper_scores_paper_type_created", table_name="paper_scores")
    op.drop_table("paper_scores")
    op.drop_index(
        "ix_reconciliation_conflicts_status_last_seen", table_name="reconciliation_conflicts"
    )
    op.drop_index(
        "ix_reconciliation_conflicts_source_record", table_name="reconciliation_conflicts"
    )
    op.drop_table("reconciliation_conflicts")
    op.drop_index("ix_citation_observations_source_observed_at", table_name="citation_observations")
    op.drop_index("ix_citation_observations_paper_observed_at", table_name="citation_observations")
    op.drop_table("citation_observations")
    op.drop_index(
        "ix_provider_observations_source_last_observed", table_name="provider_observations"
    )
    op.drop_index("ix_provider_observations_paper_id", table_name="provider_observations")
    op.drop_table("provider_observations")
    op.drop_index("ix_ranking_runs_status", table_name="ranking_runs")
    op.drop_index("ix_ranking_runs_profile_started", table_name="ranking_runs")
    op.drop_table("ranking_runs")
    op.drop_index("ix_source_run_results_status", table_name="source_run_results")
    op.drop_index("ix_source_run_results_ingestion_run_id", table_name="source_run_results")
    op.drop_table("source_run_results")
    op.drop_index("ix_ingestion_runs_status", table_name="ingestion_runs")
    op.drop_index("ix_ingestion_runs_started_at", table_name="ingestion_runs")
    op.drop_table("ingestion_runs")

    with op.batch_alter_table("paper_sources") as batch_op:
        batch_op.create_unique_constraint(
            "uq_paper_sources_paper_source", ["paper_id", "source_name"]
        )
    op.drop_column("papers", "topics")
