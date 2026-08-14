from __future__ import annotations

from logging.config import fileConfig

from alembic import context

from paper_radar.db import models as _models  # noqa: F401
from paper_radar.db.base import Base
from paper_radar.db.session import create_engine

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata

_SQLITE_ENUM_CHECK_NAMES = frozenset(
    {
        "identifier_namespace",
        "paper_status",
        "provider_observation_publication_status",
        "publication_status",
    }
)


def include_schema_object(
    _object: object,
    name: str | None,
    type_: str,
    reflected: bool,
    compare_to: object | None,
) -> bool:
    """Ignore only SQLite's reflected duplicates of type-generated enum checks.

    SQLAlchemy emits these named checks from ``Enum(create_constraint=True)``,
    but Alembic's SQLite reflection does not associate them back with the model
    Enum and otherwise reports false ``remove_constraint`` drift.
    """

    return not (
        type_ == "check_constraint"
        and reflected
        and compare_to is None
        and name in _SQLITE_ENUM_CHECK_NAMES
    )


def configured_database_url() -> str:
    database_url = config.get_main_option("sqlalchemy.url")
    if not database_url:
        msg = "Alembic requires a configured sqlalchemy.url"
        raise RuntimeError(msg)
    return database_url


def run_migrations_offline() -> None:
    """Run migrations without creating an Engine."""
    database_url = configured_database_url()
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        include_object=include_schema_object,
        render_as_batch=database_url.startswith("sqlite"),
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations with the application's configured Engine."""
    connectable = create_engine(configured_database_url())

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            include_object=include_schema_object,
            render_as_batch=connection.dialect.name == "sqlite",
        )

        with context.begin_transaction():
            context.run_migrations()

    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
