from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import func, select

from paper_radar.db.models import Paper, PaperIdentifier, PaperSource
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.enums import RunStatus
from paper_radar.domain.errors import SourceUnavailable
from paper_radar.domain.models import PaperRecord
from paper_radar.ingestion.service import IngestionService
from paper_radar.sources.arxiv import parse_atom_response

FIXTURES = Path(__file__).parents[1] / "fixtures"
WINDOW_START = datetime(2024, 8, 20, tzinfo=UTC)
WINDOW_END = datetime(2024, 8, 24, tzinfo=UTC)
OBSERVED_AT = datetime(2024, 8, 24, 1, tzinfo=UTC)


@dataclass(slots=True)
class StaticSource:
    records: list[PaperRecord]
    failure: SourceUnavailable | None = None
    name: str = "arxiv"

    async def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]:
        assert since == WINDOW_START
        assert until == WINDOW_END
        for record in self.records:
            yield record
        if self.failure is not None:
            raise self.failure


def _database_url(tmp_path: Path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'ingestion.sqlite').as_posix()}"


def _record() -> PaperRecord:
    page = parse_atom_response((FIXTURES / "arxiv_feed.xml").read_bytes())
    return page.records[0]


@pytest.mark.asyncio
async def test_fixture_ingestion_is_idempotent_when_run_twice(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    service = IngestionService(
        sources=[StaticSource([_record()])],
        session_factory=session_factory,
        clock=lambda: OBSERVED_AT,
    )

    first = await service.run(since=WINDOW_START, until=WINDOW_END)
    second = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert first.status is RunStatus.SUCCESS
    assert first.fetched_by_source == {"arxiv": 1}
    assert (first.inserted, first.updated, first.deduplicated) == (1, 0, 0)
    assert second.status is RunStatus.SUCCESS
    assert (second.inserted, second.updated, second.deduplicated) == (0, 0, 1)
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
        assert session.scalar(select(func.count()).select_from(PaperSource)) == 1
        assert session.scalar(select(func.count()).select_from(PaperIdentifier)) == 2
        source = session.scalar(select(PaperSource))
        assert source is not None
        assert source.source_record_id == "2408.12345v2"
        assert source.source_version == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_v1_and_v2_converge_to_one_canonical_paper(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    v2 = _record()
    v1 = v2.model_copy(
        update={
            "title": "A Synthetic Study of Text Provenance, First Version",
            "abstract": "The first version.",
            "arxiv_version": 1,
            "source_record_id": "2408.12345v1",
            "updated_at": v2.published_at,
            "source_url": "https://arxiv.org/abs/2408.12345v1",
            "pdf_url": "https://arxiv.org/pdf/2408.12345v1",
        }
    )
    service = IngestionService(
        sources=[StaticSource([v1, v2])],
        session_factory=session_factory,
        clock=lambda: OBSERVED_AT,
    )

    first = await service.run(since=WINDOW_START, until=WINDOW_END)
    second = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert (first.inserted, first.updated, first.deduplicated) == (1, 1, 0)
    assert (second.inserted, second.updated, second.deduplicated) == (0, 0, 2)
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        source = session.scalar(select(PaperSource))
        assert paper is not None
        assert source is not None
        assert paper.title == v2.title
        assert paper.updated_at == v2.updated_at
        assert source.source_version == 2
        assert source.source_record_id == "2408.12345v2"
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
    engine.dispose()


@pytest.mark.asyncio
async def test_same_title_with_different_arxiv_ids_is_not_merged(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    first = _record()
    second = first.model_copy(
        update={
            "arxiv_id": "2408.99999",
            "source_record_id": "2408.99999v1",
            "arxiv_version": 1,
            "doi": None,
            "source_url": "https://arxiv.org/abs/2408.99999v1",
            "pdf_url": "https://arxiv.org/pdf/2408.99999v1",
        }
    )
    service = IngestionService(
        sources=[StaticSource([first, second])],
        session_factory=session_factory,
        clock=lambda: OBSERVED_AT,
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.inserted == 2
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Paper)) == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_source_failure_after_a_record_is_structured_partial_success(
    tmp_path: Path,
) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    failure = SourceUnavailable("synthetic transient outage", source="arxiv")
    service = IngestionService(
        sources=[StaticSource([_record()], failure=failure)],
        session_factory=session_factory,
        clock=lambda: OBSERVED_AT,
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.PARTIAL_SUCCESS
    assert result.inserted == 1
    assert result.fetched_by_source == {"arxiv": 1}
    assert "SourceUnavailable" in result.source_failures["arxiv"]
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
    engine.dispose()


@pytest.mark.asyncio
async def test_empty_source_is_a_successful_zero_result_run(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    service = IngestionService(
        sources=[StaticSource([])],
        session_factory=create_session_factory(engine),
        clock=lambda: OBSERVED_AT,
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert result.fetched_by_source == {"arxiv": 0}
    assert (result.inserted, result.updated, result.deduplicated) == (0, 0, 0)
    engine.dispose()
