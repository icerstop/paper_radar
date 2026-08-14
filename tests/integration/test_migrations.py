from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

import pytest
from sqlalchemy import delete, func, inspect, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from paper_radar.db.models import (
    CitationObservation,
    IngestionRun,
    Paper,
    PaperAuthor,
    PaperIdentifier,
    PaperScore,
    PaperSource,
    ProviderObservation,
    RankingRun,
    ReconciliationConflict,
    SourceRunResult,
)
from paper_radar.db.repositories import PaperRepository
from paper_radar.db.session import (
    check_database_migrations,
    create_engine,
    create_session_factory,
    downgrade_database,
    ensure_sqlite_parent,
    upgrade_database,
)
from paper_radar.domain.enums import PublicationStatus
from paper_radar.domain.models import PaperRecord

MILESTONE_B_TABLES = {
    "alembic_version",
    "paper_authors",
    "paper_identifiers",
    "paper_sources",
    "papers",
}
MILESTONE_CD_TABLES = {
    "citation_observations",
    "ingestion_runs",
    "paper_scores",
    "provider_observations",
    "ranking_runs",
    "reconciliation_conflicts",
    "source_run_results",
}


def _database_url(tmp_path: Path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'migration.sqlite').as_posix()}"


def _insert_0001_fixture(connection: Connection) -> None:
    connection.execute(
        text(
            """
            INSERT INTO papers (
                id, canonical_key, title, normalized_title, abstract, categories,
                published_at, updated_at, venue, publication_status, status,
                created_at, last_seen_at
            ) VALUES (
                1, 'arxiv:2408.12345', 'Milestone B paper', 'milestone b paper',
                'Original abstract', '["cs.CL"]', '2024-08-12 10:00:00.000000',
                '2024-08-12 11:00:00.000000', 'arXiv', 'PREPRINT', 'QUEUED',
                '2024-08-12 12:00:00.000000', '2024-08-15 11:00:00.000000'
            )
            """
        )
    )
    connection.execute(
        text(
            """
            INSERT INTO paper_identifiers (id, paper_id, namespace, value)
            VALUES (1, 1, 'arxiv', '2408.12345')
            """
        )
    )
    connection.execute(
        text(
            """
            INSERT INTO paper_sources (
                id, paper_id, source_name, source_record_id, source_version,
                source_url, pdf_url, published_at, updated_at, first_seen_at, last_seen_at
            ) VALUES (
                1, 1, 'arxiv', '2408.12345v2', 2,
                'https://arxiv.org/abs/2408.12345v2',
                'https://arxiv.org/pdf/2408.12345v2',
                '2024-08-13 08:00:00.000000', '2024-08-14 09:00:00.000000',
                '2024-08-14 10:00:00.000000', '2024-08-15 11:00:00.000000'
            )
            """
        )
    )
    connection.execute(
        text(
            """
            INSERT INTO paper_authors (id, paper_id, position, name, normalized_name)
            VALUES (1, 1, 0, 'Ada Lovelace', 'ada lovelace')
            """
        )
    )


def test_migration_history_is_packaged_with_database_code() -> None:
    migration_root = files("paper_radar.db").joinpath("alembic")

    assert migration_root.is_dir()
    assert migration_root.joinpath("env.py").is_file()
    assert migration_root.joinpath("script.py.mako").is_file()
    assert migration_root.joinpath("versions", "0001_initial_schema.py").is_file()
    assert migration_root.joinpath("versions", "0002_multi_source_ranking.py").is_file()


def test_upgrade_does_not_depend_on_checkout_or_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unrelated_directory = tmp_path / "unrelated-working-directory"
    unrelated_directory.mkdir()
    monkeypatch.chdir(unrelated_directory)
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'outside.sqlite').as_posix()}"

    upgrade_database(database_url)

    engine = create_engine(database_url)
    assert {"papers", "paper_identifiers", "paper_sources", "paper_authors"} <= set(
        inspect(engine).get_table_names()
    )
    engine.dispose()


def test_explicit_0001_upgrade_preserves_milestone_b_schema(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url, "0001_initial_schema")
    engine = create_engine(database_url)
    inspector = inspect(engine)

    assert set(inspector.get_table_names()) == MILESTONE_B_TABLES
    assert {column["name"] for column in inspector.get_columns("papers")} == {
        "id",
        "canonical_key",
        "title",
        "normalized_title",
        "abstract",
        "categories",
        "published_at",
        "updated_at",
        "venue",
        "publication_status",
        "status",
        "created_at",
        "last_seen_at",
    }
    identifier_uniques = {
        constraint["name"] for constraint in inspector.get_unique_constraints("paper_identifiers")
    }
    assert "uq_paper_identifiers_namespace_value" in identifier_uniques
    source_uniques = {
        constraint["name"] for constraint in inspector.get_unique_constraints("paper_sources")
    }
    assert source_uniques == {
        "uq_paper_sources_paper_source",
        "uq_paper_sources_source_record",
    }
    author_uniques = {
        constraint["name"] for constraint in inspector.get_unique_constraints("paper_authors")
    }
    assert "uq_paper_authors_paper_position" in author_uniques
    paper_checks = {item["name"] for item in inspector.get_check_constraints("papers")}
    assert {"paper_status", "publication_status"} <= paper_checks
    namespace_checks = {
        item["name"] for item in inspector.get_check_constraints("paper_identifiers")
    }
    assert "identifier_namespace" in namespace_checks
    for table_name in ("paper_identifiers", "paper_sources", "paper_authors"):
        foreign_keys = inspector.get_foreign_keys(table_name)
        assert len(foreign_keys) == 1
        assert foreign_keys[0]["referred_table"] == "papers"
        assert foreign_keys[0]["options"]["ondelete"] == "CASCADE"

    with engine.connect() as connection:
        assert connection.scalar(text("PRAGMA foreign_keys")) == 1
    engine.dispose()


def test_clean_head_contains_multi_source_and_ranking_schema(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    inspector = inspect(engine)

    assert set(inspector.get_table_names()) == MILESTONE_B_TABLES | MILESTONE_CD_TABLES
    assert "topics" in {column["name"] for column in inspector.get_columns("papers")}
    source_uniques = {
        constraint["name"] for constraint in inspector.get_unique_constraints("paper_sources")
    }
    assert source_uniques == {"uq_paper_sources_source_record"}

    provider_uniques = {
        constraint["name"]
        for constraint in inspector.get_unique_constraints("provider_observations")
    }
    assert provider_uniques == {"uq_provider_observations_source_payload_hash"}
    citation_checks = {
        constraint["name"]
        for constraint in inspector.get_check_constraints("citation_observations")
    }
    assert {
        "ck_citation_observations_citation_count_nonnegative",
        "ck_citation_observations_influential_count_nonnegative",
        "ck_citation_observations_reference_count_nonnegative",
        "ck_citation_observations_has_count",
    } <= citation_checks
    score_checks = {
        constraint["name"] for constraint in inspector.get_check_constraints("paper_scores")
    }
    assert "ck_paper_scores_value_range" in score_checks

    provider_foreign_keys = {
        constraint["name"]: constraint
        for constraint in inspector.get_foreign_keys("provider_observations")
    }
    assert provider_foreign_keys["fk_provider_observations_paper_id"]["options"]["ondelete"] == (
        "CASCADE"
    )
    assert (
        provider_foreign_keys["fk_provider_observations_paper_source_id"]["options"]["ondelete"]
        == "CASCADE"
    )
    assert (
        provider_foreign_keys["fk_provider_observations_source_run_result_id"]["options"][
            "ondelete"
        ]
        == "SET NULL"
    )
    engine.dispose()


def test_populated_0001_upgrades_to_head_without_data_loss(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url, "0001_initial_schema")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        _insert_0001_fixture(connection)
    engine.dispose()

    upgrade_database(database_url)

    engine = create_engine(database_url)
    inspector = inspect(engine)
    assert set(inspector.get_table_names()) == MILESTONE_B_TABLES | MILESTONE_CD_TABLES
    with engine.begin() as connection:
        row = connection.execute(
            text("SELECT title, status, topics FROM papers WHERE id = 1")
        ).one()
        assert tuple(row) == ("Milestone B paper", "QUEUED", "[]")
        assert connection.scalar(text("SELECT count(*) FROM paper_identifiers")) == 1
        assert connection.scalar(text("SELECT count(*) FROM paper_authors")) == 1
        assert connection.scalar(text("SELECT count(*) FROM paper_sources")) == 1

        # 0002 intentionally permits multiple records from one provider for a paper.
        connection.execute(
            text(
                """
                INSERT INTO paper_sources (
                    paper_id, source_name, source_record_id, first_seen_at, last_seen_at
                ) VALUES (
                    1, 'arxiv', '2408.12345v3', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                """
            )
        )
        assert connection.scalar(text("SELECT count(*) FROM paper_sources")) == 2

    session_factory = create_session_factory(engine)
    with session_factory() as session:
        observation = session.scalar(select(ProviderObservation))
        assert observation is not None
        assert observation.paper_id == 1
        assert observation.paper_source_id == 1
        assert observation.payload_hash == sha256(b"milestone_b_backfill:1").hexdigest()
        assert observation.title == "Milestone B paper"
        assert observation.normalized_title == "milestone b paper"
        assert observation.abstract == "Original abstract"
        assert observation.authors == ["Ada Lovelace"]
        assert observation.categories == ["cs.CL"]
        assert observation.topics == []
        assert observation.published_at == datetime(2024, 8, 13, 8, tzinfo=UTC)
        assert observation.updated_at == datetime(2024, 8, 14, 9, tzinfo=UTC)
        assert observation.provider_updated_at == datetime(2024, 8, 14, 9, tzinfo=UTC)
        assert observation.first_observed_at == datetime(2024, 8, 14, 10, tzinfo=UTC)
        assert observation.last_observed_at == datetime(2024, 8, 15, 11, tzinfo=UTC)
        assert observation.source_url == "https://arxiv.org/abs/2408.12345v2"
        assert observation.pdf_url == "https://arxiv.org/pdf/2408.12345v2"
        assert observation.external_ids == {"arxiv": "2408.12345"}
        assert observation.source_metadata == {
            "source_record_id": "2408.12345v2",
            "source_version": 2,
        }
        assert observation.reconciliation_method == "milestone_b_backfill"
        assert observation.reconciliation_version == "1"
    engine.dispose()


def test_0002_downgrade_to_0001_preserves_milestone_b_data(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url, "0001_initial_schema")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        _insert_0001_fixture(connection)
    engine.dispose()

    upgrade_database(database_url, "0002_multi_source_ranking")
    downgrade_database(database_url, "0001_initial_schema")

    engine = create_engine(database_url)
    inspector = inspect(engine)
    assert set(inspector.get_table_names()) == MILESTONE_B_TABLES
    assert "topics" not in {column["name"] for column in inspector.get_columns("papers")}
    source_uniques = {
        constraint["name"] for constraint in inspector.get_unique_constraints("paper_sources")
    }
    assert source_uniques == {
        "uq_paper_sources_paper_source",
        "uq_paper_sources_source_record",
    }
    with engine.connect() as connection:
        paper_row = connection.execute(text("SELECT title, status FROM papers WHERE id = 1")).one()
        assert tuple(paper_row) == ("Milestone B paper", "QUEUED")
        assert connection.scalar(text("SELECT count(*) FROM paper_identifiers")) == 1
        assert connection.scalar(text("SELECT count(*) FROM paper_authors")) == 1
        assert connection.scalar(text("SELECT count(*) FROM paper_sources")) == 1
    engine.dispose()


def test_0002_downgrade_collapses_multi_record_provider_sources_deterministically(
    tmp_path: Path,
) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url, "0001_initial_schema")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        _insert_0001_fixture(connection)
    engine.dispose()
    upgrade_database(database_url)

    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO paper_sources (
                    paper_id, source_name, source_record_id,
                    first_seen_at, last_seen_at
                ) VALUES
                    (1, 'openalex', 'W100', '2026-08-10 00:00:00', '2026-08-11 00:00:00'),
                    (1, 'openalex', 'W200', '2026-08-10 00:00:00', '2026-08-12 00:00:00')
                """
            )
        )
    engine.dispose()

    downgrade_database(database_url, "0001_initial_schema")

    engine = create_engine(database_url)
    with engine.connect() as connection:
        openalex_rows = connection.execute(
            text(
                """
                SELECT source_record_id
                FROM paper_sources
                WHERE paper_id = 1 AND source_name = 'openalex'
                """
            )
        ).scalars()
        assert list(openalex_rows) == ["W200"]
        assert connection.scalar(text("SELECT count(*) FROM paper_sources")) == 2
    engine.dispose()


def test_named_enum_check_rejects_uncontrolled_status(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    with engine.begin() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                """
                INSERT INTO papers (
                    canonical_key, title, normalized_title, categories,
                    publication_status, status, created_at, last_seen_at
                ) VALUES (
                    'source:test:1', 'Title', 'title', '[]',
                    'UNKNOWN', 'FREE_TEXT', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                """
            )
        )
    engine.dispose()


def test_database_foreign_keys_cascade_on_bulk_delete(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    record = PaperRecord(
        title="Cascade Test",
        authors=["One Author"],
        arxiv_id="2408.54321",
        arxiv_version=1,
        source_name="arxiv",
        source_record_id="2408.54321v1",
        publication_status=PublicationStatus.PREPRINT,
    )
    with session_factory.begin() as session:
        result = PaperRepository(session).upsert(
            record,
            seen_at=datetime.now(UTC),
        )
    with session_factory.begin() as session:
        session.execute(delete(Paper).where(Paper.id == result.paper_id))
    with session_factory() as session:
        assert session.scalar(select(PaperIdentifier.id)) is None
        assert session.scalar(select(PaperSource.id)) is None
        assert session.scalar(select(PaperAuthor.id)) is None
    engine.dispose()


def test_0002_material_tables_preserve_history_and_apply_cascades(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    observed_at = datetime(2026, 8, 14, 12, tzinfo=UTC)
    record = PaperRecord(
        title="Multi-source paper",
        authors=["Ada Lovelace"],
        arxiv_id="2408.60000",
        arxiv_version=1,
        source_name="arxiv",
        source_record_id="2408.60000v1",
        publication_status=PublicationStatus.PREPRINT,
    )

    with session_factory.begin() as session:
        result = PaperRepository(session).upsert(record, seen_at=observed_at)
        paper = session.get(Paper, result.paper_id)
        assert paper is not None
        paper_source = paper.sources[0]

        ingestion_run = IngestionRun(
            id="00000000-0000-0000-0000-000000000001",
            since_at=observed_at,
            until_at=observed_at.replace(day=15),
            started_at=observed_at,
            status="RUNNING",
        )
        source_result = SourceRunResult(
            ingestion_run=ingestion_run,
            source_name="arxiv",
            started_at=observed_at,
            status="RUNNING",
        )
        provider_observation = ProviderObservation(
            paper=paper,
            paper_source=paper_source,
            source_run_result=source_result,
            payload_hash="provider-hash",
            title=record.title,
            normalized_title="multi source paper",
            external_ids={"arxiv": "2408.60000"},
            source_metadata={"primary_location": "arXiv"},
            first_observed_at=observed_at,
            last_observed_at=observed_at,
        )
        citation_observation = CitationObservation(
            paper=paper,
            paper_source=paper_source,
            source_run_result=source_result,
            citation_count=3,
            influential_citation_count=1,
            reference_count=12,
            payload_hash="citation-hash",
            observed_at=observed_at,
        )
        conflict = ReconciliationConflict(
            source_run_result=source_result,
            source_name="arxiv",
            source_record_id="2408.60000v1",
            conflict_type="CONTRADICTORY_DOI",
            fingerprint="conflict-hash",
            first_seen_at=observed_at,
            last_seen_at=observed_at,
        )
        ranking_run = RankingRun(
            id="00000000-0000-0000-0000-000000000002",
            profile_name="thesis_ai_nlp",
            profile_version="v1",
            algorithm_version="lexical-v1",
            config_hash="config-hash",
            window_start=observed_at,
            window_end=observed_at.replace(day=15),
            started_at=observed_at,
            status="RUNNING",
        )
        score = PaperScore(
            ranking_run=ranking_run,
            paper=paper,
            score_type="thesis_relevance",
            score_value=83.0,
            reasons=[{"feature": "authorship", "contribution": 35}],
            features={"title_weight": 2},
            input_hash="score-input-hash",
            created_at=observed_at,
        )
        session.add_all([provider_observation, citation_observation, conflict, score])

    with session_factory() as session:
        observation = session.scalar(
            select(ProviderObservation).where(ProviderObservation.payload_hash == "provider-hash")
        )
        assert observation is not None
        assert observation.source_metadata == {"primary_location": "arXiv"}
        assert session.scalar(select(func.count()).select_from(CitationObservation)) == 1
        assert session.scalar(select(func.count()).select_from(PaperScore)) == 1

    # Deleting run diagnostics retains scientific observations and conflicts.
    with session_factory.begin() as session:
        session.execute(delete(IngestionRun))
    with session_factory() as session:
        assert session.scalar(select(SourceRunResult.id)) is None
        assert session.scalar(select(ProviderObservation.source_run_result_id)) is None
        assert session.scalar(select(CitationObservation.source_run_result_id)) is None
        assert session.scalar(select(ReconciliationConflict.source_run_result_id)) is None

    # Deleting a paper removes paper-bound observations/scores, not run history/conflicts.
    with session_factory.begin() as session:
        session.execute(delete(Paper).where(Paper.id == result.paper_id))
    with session_factory() as session:
        assert session.scalar(select(ProviderObservation.id)) is None
        assert session.scalar(select(CitationObservation.id)) is None
        assert session.scalar(select(PaperScore.id)) is None
        assert session.scalar(select(RankingRun.id)) is not None
        assert session.scalar(select(ReconciliationConflict.id)) is not None
    engine.dispose()


def test_0002_unique_and_value_constraints_are_enforced(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    with engine.begin() as connection:
        _insert_0001_fixture(connection)
        connection.execute(
            text(
                """
                INSERT INTO provider_observations (
                    paper_id, paper_source_id, payload_hash,
                    first_observed_at, last_observed_at
                ) VALUES (
                    1, 1, 'same-hash', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                """
            )
        )

    with engine.begin() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                """
                INSERT INTO provider_observations (
                    paper_id, paper_source_id, payload_hash,
                    first_observed_at, last_observed_at
                ) VALUES (
                    1, 1, 'same-hash', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                )
                """
            )
        )

    with engine.begin() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                """
                INSERT INTO citation_observations (
                    paper_id, paper_source_id, citation_count, payload_hash, observed_at
                ) VALUES (1, 1, -1, 'negative-count', CURRENT_TIMESTAMP)
                """
            )
        )

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO ranking_runs (
                    id, profile_name, profile_version, algorithm_version, config_hash,
                    window_start, window_end, started_at
                ) VALUES (
                    'ranking-run', 'profile', 'v1', 'algorithm-v1', 'config-hash',
                    '2026-08-14 00:00:00', '2026-08-15 00:00:00', CURRENT_TIMESTAMP
                )
                """
            )
        )
    with engine.begin() as connection, pytest.raises(IntegrityError):
        connection.execute(
            text(
                """
                INSERT INTO paper_scores (
                    ranking_run_id, paper_id, score_type, score_value, input_hash, created_at
                ) VALUES (
                    'ranking-run', 1, 'thesis_relevance', 101, 'input-hash', CURRENT_TIMESTAMP
                )
                """
            )
        )
    engine.dispose()


def test_migration_downgrade_and_reupgrade_round_trip(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    downgrade_database(database_url)

    engine = create_engine(database_url)
    assert not (
        {"papers", "paper_identifiers", "paper_sources", "paper_authors"}
        & set(inspect(engine).get_table_names())
    )
    engine.dispose()


def test_alembic_reports_no_material_schema_drift_at_head(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)

    check_database_migrations(database_url)

    upgrade_database(database_url)
    engine = create_engine(database_url)
    assert {"papers", "paper_identifiers", "paper_sources", "paper_authors"} <= set(
        inspect(engine).get_table_names()
    )
    engine.dispose()


def test_ensure_sqlite_parent_creates_only_parent_directory(tmp_path: Path) -> None:
    database_path = tmp_path / "nested" / "data" / "paper-radar.sqlite"
    result = ensure_sqlite_parent(f"sqlite+pysqlite:///{database_path.as_posix()}")
    assert result == database_path.resolve()
    assert database_path.parent.is_dir()
    assert not database_path.exists()
