"""SQLAlchemy persistence for Paper Radar."""

from paper_radar.db.base import Base
from paper_radar.db.migrations import downgrade_database, upgrade_database
from paper_radar.db.models import Paper, PaperAuthor, PaperIdentifier, PaperSource
from paper_radar.db.repositories import IdentityConflictError, PaperRepository, UpsertResult
from paper_radar.db.session import (
    create_engine,
    create_session_factory,
    ensure_sqlite_parent,
)

__all__ = [
    "Base",
    "IdentityConflictError",
    "Paper",
    "PaperAuthor",
    "PaperIdentifier",
    "PaperRepository",
    "PaperSource",
    "UpsertResult",
    "create_engine",
    "create_session_factory",
    "downgrade_database",
    "ensure_sqlite_parent",
    "upgrade_database",
]
