"""Create the deterministic ingestion schema.

Revision ID: 0001_initial_schema
Revises: None
Create Date: 2026-08-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from paper_radar.db.types import UTCDateTime

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PUBLICATION_STATUSES = ("UNKNOWN", "PREPRINT", "PUBLISHED", "RETRACTED")
PAPER_STATUSES = (
    "DISCOVERED",
    "NORMALIZED",
    "ENRICHED",
    "SCORED",
    "QUEUED",
    "SELECTED",
    "ANALYZING",
    "ANALYZED",
    "READY_TO_WRITE",
    "POST_DRAFTED",
    "PROCESSED",
    "SKIPPED",
    "FAILED_RETRYABLE",
    "FAILED_PERMANENT",
)
IDENTIFIER_NAMESPACES = ("arxiv", "doi", "semantic_scholar", "openalex", "acl", "hf")


def upgrade() -> None:
    publication_status = sa.Enum(
        *PUBLICATION_STATUSES,
        name="publication_status",
        native_enum=False,
        create_constraint=True,
    )
    paper_status = sa.Enum(
        *PAPER_STATUSES,
        name="paper_status",
        native_enum=False,
        create_constraint=True,
    )
    identifier_namespace = sa.Enum(
        *IDENTIFIER_NAMESPACES,
        name="identifier_namespace",
        native_enum=False,
        create_constraint=True,
    )

    op.create_table(
        "papers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("canonical_key", sa.String(length=512), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("normalized_title", sa.Text(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=True),
        sa.Column("categories", sa.JSON(), server_default=sa.text("'[]'"), nullable=False),
        sa.Column("published_at", UTCDateTime(), nullable=True),
        sa.Column("updated_at", UTCDateTime(), nullable=True),
        sa.Column("venue", sa.String(length=512), nullable=True),
        sa.Column(
            "publication_status",
            publication_status,
            server_default="UNKNOWN",
            nullable=False,
        ),
        sa.Column("status", paper_status, server_default="DISCOVERED", nullable=False),
        sa.Column(
            "created_at",
            UTCDateTime(),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            UTCDateTime(),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(trim(canonical_key)) > 0", name="ck_papers_canonical_key_not_blank"
        ),
        sa.CheckConstraint("length(trim(title)) > 0", name="ck_papers_title_not_blank"),
        sa.PrimaryKeyConstraint("id", name="pk_papers"),
        sa.UniqueConstraint("canonical_key", name="uq_papers_canonical_key"),
    )
    op.create_index("ix_papers_normalized_title", "papers", ["normalized_title"])
    op.create_index("ix_papers_status", "papers", ["status"])
    op.create_index("ix_papers_last_seen_at", "papers", ["last_seen_at"])

    op.create_table(
        "paper_identifiers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("namespace", identifier_namespace, nullable=False),
        sa.Column("value", sa.String(length=512), nullable=False),
        sa.CheckConstraint("length(trim(value)) > 0", name="ck_paper_identifiers_value_not_blank"),
        sa.ForeignKeyConstraint(
            ["paper_id"], ["papers.id"], name="fk_paper_identifiers_paper_id", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_paper_identifiers"),
        sa.UniqueConstraint("namespace", "value", name="uq_paper_identifiers_namespace_value"),
    )
    op.create_index("ix_paper_identifiers_paper_id", "paper_identifiers", ["paper_id"])

    op.create_table(
        "paper_sources",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("source_name", sa.String(length=64), nullable=False),
        sa.Column("source_record_id", sa.String(length=512), nullable=False),
        sa.Column("source_version", sa.Integer(), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("pdf_url", sa.Text(), nullable=True),
        sa.Column("published_at", UTCDateTime(), nullable=True),
        sa.Column("updated_at", UTCDateTime(), nullable=True),
        sa.Column("first_seen_at", UTCDateTime(), nullable=False),
        sa.Column("last_seen_at", UTCDateTime(), nullable=False),
        sa.CheckConstraint(
            "length(trim(source_name)) > 0", name="ck_paper_sources_source_name_not_blank"
        ),
        sa.CheckConstraint(
            "length(trim(source_record_id)) > 0",
            name="ck_paper_sources_source_record_id_not_blank",
        ),
        sa.CheckConstraint(
            "source_version IS NULL OR source_version >= 1",
            name="ck_paper_sources_source_version_positive",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"], ["papers.id"], name="fk_paper_sources_paper_id", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_paper_sources"),
        sa.UniqueConstraint("paper_id", "source_name", name="uq_paper_sources_paper_source"),
        sa.UniqueConstraint(
            "source_name", "source_record_id", name="uq_paper_sources_source_record"
        ),
    )
    op.create_index("ix_paper_sources_paper_id", "paper_sources", ["paper_id"])

    op.create_table(
        "paper_authors",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=512), nullable=False),
        sa.Column("normalized_name", sa.String(length=512), nullable=False),
        sa.CheckConstraint("position >= 0", name="ck_paper_authors_position_nonnegative"),
        sa.CheckConstraint("length(trim(name)) > 0", name="ck_paper_authors_name_not_blank"),
        sa.ForeignKeyConstraint(
            ["paper_id"], ["papers.id"], name="fk_paper_authors_paper_id", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_paper_authors"),
        sa.UniqueConstraint("paper_id", "position", name="uq_paper_authors_paper_position"),
    )
    op.create_index("ix_paper_authors_paper_id", "paper_authors", ["paper_id"])
    op.create_index("ix_paper_authors_normalized_name", "paper_authors", ["normalized_name"])


def downgrade() -> None:
    op.drop_index("ix_paper_authors_normalized_name", table_name="paper_authors")
    op.drop_index("ix_paper_authors_paper_id", table_name="paper_authors")
    op.drop_table("paper_authors")
    op.drop_index("ix_paper_sources_paper_id", table_name="paper_sources")
    op.drop_table("paper_sources")
    op.drop_index("ix_paper_identifiers_paper_id", table_name="paper_identifiers")
    op.drop_table("paper_identifiers")
    op.drop_index("ix_papers_last_seen_at", table_name="papers")
    op.drop_index("ix_papers_status", table_name="papers")
    op.drop_index("ix_papers_normalized_title", table_name="papers")
    op.drop_table("papers")
