from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, event
from sqlalchemy import create_engine as sqlalchemy_create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker


def ensure_sqlite_parent(database_url: str) -> Path | None:
    """Create the parent of a file-backed SQLite database and return its path."""
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite" or not url.database:
        return None
    if url.database == ":memory:" or url.database.startswith("file:"):
        return None

    database_path = Path(url.database).expanduser()
    if not database_path.is_absolute():
        database_path = Path.cwd() / database_path
    database_path = database_path.resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return database_path


def create_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create an Engine with SQLite integrity behavior enabled."""
    ensure_sqlite_parent(database_url)
    url = make_url(database_url)
    connect_args: dict[str, Any] = {}
    if url.get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False

    engine = sqlalchemy_create_engine(
        database_url,
        echo=echo,
        future=True,
        connect_args=connect_args,
    )

    if url.get_backend_name() == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return sessions that keep ORM objects usable through transaction commits."""
    return sessionmaker(bind=engine, class_=Session, expire_on_commit=False)


@contextmanager
def _alembic_config(database_url: str) -> Iterator[Config]:
    """Yield a config backed by migration resources shipped inside the package."""
    migration_resource = files("paper_radar.db").joinpath("alembic")
    if not migration_resource.is_dir():
        msg = "The installed paper_radar package does not contain Alembic migration resources"
        raise FileNotFoundError(msg)

    # ``as_file`` also supports importers whose resources are not already exposed
    # as ordinary paths. The context must remain open for the entire Alembic run.
    with as_file(migration_resource) as migration_path:
        config = Config()
        config.set_main_option("script_location", str(migration_path).replace("%", "%%"))
        # Alembic uses ConfigParser interpolation; literal percent signs must be escaped.
        config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
        yield config


def upgrade_database(database_url: str, revision: str = "head") -> None:
    """Upgrade a configured database using the checked-in migration history."""
    ensure_sqlite_parent(database_url)
    with _alembic_config(database_url) as config:
        command.upgrade(config, revision)


def downgrade_database(database_url: str, revision: str = "base") -> None:
    """Downgrade a configured database, primarily for migration verification."""
    with _alembic_config(database_url) as config:
        command.downgrade(config, revision)


def check_database_migrations(database_url: str) -> None:
    """Raise if ORM metadata has material drift from an upgraded database."""

    with _alembic_config(database_url) as config:
        command.check(config)
