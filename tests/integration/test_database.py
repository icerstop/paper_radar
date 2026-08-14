from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from paper_radar.db.models import Paper, PaperSource
from paper_radar.db.repositories import IdentityConflictError, PaperRepository
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.enums import PaperStatus, PublicationStatus, UpsertAction
from paper_radar.domain.models import PaperRecord

PUBLISHED_AT = datetime(2026, 8, 10, 9, 0, tzinfo=UTC)
UPDATED_V1 = datetime(2026, 8, 10, 9, 0, tzinfo=UTC)
UPDATED_V2 = datetime(2026, 8, 12, 11, 30, tzinfo=UTC)
SEEN_AT = datetime(2026, 8, 14, 8, 0, tzinfo=UTC)


def _database_url(tmp_path: Path) -> str:
    path = tmp_path / "paper-radar.sqlite"
    return f"sqlite+pysqlite:///{path.as_posix()}"


def _session_factory(tmp_path: Path) -> tuple[sessionmaker[Session], Engine]:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    return create_session_factory(engine), engine


def _arxiv_record(
    *,
    version: int = 1,
    title: str = "A Deterministic Paper",
    abstract: str | None = "The first abstract.",
    authors: list[str] | None = None,
    categories: list[str] | None = None,
    venue: str | None = "arXiv",
    source_url: str | None = None,
    pdf_url: str | None = None,
    updated_at: datetime | None = None,
) -> PaperRecord:
    return PaperRecord(
        title=title,
        abstract=abstract,
        authors=["Ada Lovelace", "Alan Turing"] if authors is None else authors,
        published_at=PUBLISHED_AT,
        updated_at=updated_at or (UPDATED_V1 if version == 1 else UPDATED_V2),
        arxiv_id="2408.12345",
        arxiv_version=version,
        doi="https://doi.org/10.1000/DEMO",
        source_name="arxiv",
        source_record_id=f"2408.12345v{version}",
        source_url=(
            source_url if source_url is not None else f"https://arxiv.org/abs/2408.12345v{version}"
        ),
        pdf_url=(pdf_url if pdf_url is not None else f"https://arxiv.org/pdf/2408.12345v{version}"),
        categories=["cs.CL", "cs.AI"] if categories is None else categories,
        venue=venue,
        publication_status=PublicationStatus.PREPRINT,
    )


def test_insert_persists_canonical_metadata_and_provenance(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    with session_factory.begin() as session:
        result = PaperRepository(session).upsert(_arxiv_record(), seen_at=SEEN_AT)

    assert result.action is UpsertAction.INSERTED
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert result.paper_id == paper.id
        assert paper.canonical_key == "arxiv:2408.12345"
        assert paper.created_at == SEEN_AT
        assert paper.last_seen_at == SEEN_AT
        assert paper.published_at == PUBLISHED_AT
        assert paper.updated_at == UPDATED_V1
        assert paper.categories == ["cs.AI", "cs.CL"]
        assert paper.status is PaperStatus.NORMALIZED
        assert [(item.namespace.value, item.value) for item in paper.identifiers] == [
            ("arxiv", "2408.12345"),
            ("doi", "10.1000/demo"),
        ]
        assert [(author.position, author.name) for author in paper.authors] == [
            (0, "Ada Lovelace"),
            (1, "Alan Turing"),
        ]
        assert len(paper.sources) == 1
        source = paper.sources[0]
        assert source.source_record_id == "2408.12345v1"
        assert source.source_version == 1
        assert source.published_at == PUBLISHED_AT
        assert source.updated_at == UPDATED_V1
        assert source.first_seen_at == SEEN_AT
        assert source.last_seen_at == SEEN_AT
    engine.dispose()


def test_contradictory_explicit_arxiv_versions_are_rejected(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    contradictory = _arxiv_record(version=2).model_copy(update={"arxiv_version": 1})

    with (
        session_factory.begin() as session,
        pytest.raises(IdentityConflictError, match="different versions"),
    ):
        PaperRepository(session).upsert(contradictory, seen_at=SEEN_AT)

    engine.dispose()


def test_identical_rerun_is_deduplicated_but_refreshes_last_seen(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    second_seen = SEEN_AT + timedelta(hours=2)
    record = _arxiv_record()

    with session_factory.begin() as session:
        first = PaperRepository(session).upsert(record, seen_at=SEEN_AT)
    with session_factory.begin() as session:
        second = PaperRepository(session).upsert(record, seen_at=second_seen)

    assert first.action is UpsertAction.INSERTED
    assert second.action is UpsertAction.DEDUPLICATED
    assert second.paper_id == first.paper_id
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
        assert session.scalar(select(func.count()).select_from(PaperSource)) == 1
        paper = session.get(Paper, first.paper_id)
        assert paper is not None
        assert paper.created_at == SEEN_AT
        assert paper.last_seen_at == second_seen
        assert paper.sources[0].first_seen_at == SEEN_AT
        assert paper.sources[0].last_seen_at == second_seen
    engine.dispose()


def test_arxiv_version_merge_is_monotonic_and_preserves_lifecycle(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    v1 = _arxiv_record()
    v2 = _arxiv_record(
        version=2,
        title="A Deterministic Paper, Revised",
        abstract="The improved second abstract.",
        authors=["Ada Lovelace", "Grace Hopper"],
        categories=["stat.ML", "cs.CL"],
        updated_at=UPDATED_V2,
    )

    with session_factory.begin() as session:
        inserted = PaperRepository(session).upsert(v1, seen_at=SEEN_AT)
    with session_factory.begin() as session:
        paper = session.get(Paper, inserted.paper_id)
        assert paper is not None
        paper.status = PaperStatus.QUEUED
    with session_factory.begin() as session:
        updated = PaperRepository(session).upsert(v2, seen_at=SEEN_AT + timedelta(hours=1))
    with session_factory.begin() as session:
        duplicate_v2 = PaperRepository(session).upsert(v2, seen_at=SEEN_AT + timedelta(hours=2))
    with session_factory.begin() as session:
        stale_v1 = PaperRepository(session).upsert(v1, seen_at=SEEN_AT + timedelta(hours=3))

    assert updated.action is UpsertAction.UPDATED
    assert duplicate_v2.action is UpsertAction.DEDUPLICATED
    assert stale_v1.action is UpsertAction.DEDUPLICATED
    with session_factory() as session:
        paper = session.get(Paper, inserted.paper_id)
        assert paper is not None
        assert paper.title == v2.title
        assert paper.abstract == v2.abstract
        assert paper.updated_at == UPDATED_V2
        assert paper.categories == ["cs.CL", "stat.ML"]
        assert paper.status is PaperStatus.QUEUED
        assert [author.name for author in paper.authors] == ["Ada Lovelace", "Grace Hopper"]
        assert paper.sources[0].source_version == 2
        assert paper.sources[0].source_record_id == "2408.12345v2"
    engine.dispose()


def test_versionless_observations_use_updated_time_without_erasing_known_version(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    v2 = _arxiv_record(version=2, title="Version Two")
    versionless_newer = v2.model_copy(
        update={
            "title": "Versionless Newer Metadata",
            "arxiv_version": None,
            "source_record_id": "2408.12345",
            "updated_at": UPDATED_V2 + timedelta(days=1),
        }
    )
    versionless_stale = versionless_newer.model_copy(
        update={
            "title": "Stale Versionless Metadata",
            "updated_at": UPDATED_V1,
        }
    )

    with session_factory.begin() as session:
        inserted = PaperRepository(session).upsert(v2, seen_at=SEEN_AT)
    with session_factory.begin() as session:
        newer = PaperRepository(session).upsert(
            versionless_newer, seen_at=SEEN_AT + timedelta(hours=1)
        )
    with session_factory.begin() as session:
        stale = PaperRepository(session).upsert(
            versionless_stale, seen_at=SEEN_AT + timedelta(hours=2)
        )

    assert newer.action is UpsertAction.UPDATED
    assert stale.action is UpsertAction.DEDUPLICATED
    with session_factory() as session:
        paper = session.get(Paper, inserted.paper_id)
        assert paper is not None
        assert paper.title == versionless_newer.title
        assert paper.updated_at == versionless_newer.updated_at
        assert paper.sources[0].source_version == 2
        assert paper.sources[0].source_record_id == "2408.12345v2"
    engine.dispose()


def test_newer_record_does_not_erase_missing_optional_metadata(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    v1 = _arxiv_record()
    v2_sparse = _arxiv_record(
        version=2,
        title="A Deterministic Paper, Revised",
        abstract=None,
        authors=[],
        categories=[],
        venue=None,
        source_url="",
        pdf_url="",
    )

    with session_factory.begin() as session:
        inserted = PaperRepository(session).upsert(v1, seen_at=SEEN_AT)
    with session_factory.begin() as session:
        result = PaperRepository(session).upsert(v2_sparse, seen_at=SEEN_AT + timedelta(hours=1))

    assert result.action is UpsertAction.UPDATED
    with session_factory() as session:
        paper = session.get(Paper, inserted.paper_id)
        assert paper is not None
        assert paper.abstract == v1.abstract
        assert paper.venue == v1.venue
        assert paper.categories == ["cs.AI", "cs.CL"]
        assert [author.name for author in paper.authors] == v1.authors
        assert paper.sources[0].source_url == v1.source_url
        assert paper.sources[0].pdf_url == v1.pdf_url
        assert paper.sources[0].source_version == 2
    engine.dispose()


def test_doi_match_links_arxiv_provenance_and_promotes_canonical_key(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    doi_record = PaperRecord(
        title="Publisher Metadata",
        authors=["Ada Lovelace"],
        published_at=PUBLISHED_AT + timedelta(days=20),
        doi="doi:10.1000/demo",
        source_name="crossref",
        source_record_id="10.1000/demo",
        source_url="https://doi.org/10.1000/demo",
        publication_status=PublicationStatus.PUBLISHED,
    )
    with session_factory.begin() as session:
        first = PaperRepository(session).upsert(doi_record, seen_at=SEEN_AT)
    with session_factory.begin() as session:
        second = PaperRepository(session).upsert(
            _arxiv_record(), seen_at=SEEN_AT + timedelta(hours=1)
        )

    assert first.paper_id == second.paper_id
    assert second.action is UpsertAction.UPDATED
    with session_factory() as session:
        paper = session.get(Paper, first.paper_id)
        assert paper is not None
        assert paper.canonical_key == "arxiv:2408.12345"
        assert paper.publication_status is PublicationStatus.PUBLISHED
        assert paper.published_at == PUBLISHED_AT
        assert {source.source_name for source in paper.sources} == {"arxiv", "crossref"}
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
    engine.dispose()


def test_naive_seen_at_is_rejected(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    with session_factory() as session, pytest.raises(ValueError, match="timezone-aware"):
        PaperRepository(session).upsert(_arxiv_record(), seen_at=datetime(2026, 8, 14))
    engine.dispose()
