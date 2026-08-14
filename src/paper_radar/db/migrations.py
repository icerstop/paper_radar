"""Programmatic Alembic entry points used by the CLI and integration tests."""

from paper_radar.db.session import (
    check_database_migrations,
    downgrade_database,
    upgrade_database,
)

__all__ = ["check_database_migrations", "downgrade_database", "upgrade_database"]
