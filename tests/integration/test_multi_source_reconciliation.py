from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from paper_radar.db.models import (
    CitationObservation,
    IngestionRun,
    Paper,
    PaperIdentifier,
    PaperSource,
    ProviderObservation,
    ReconciliationConflict,
    SourceRunResult,
)
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.enums import PublicationStatus, RunStatus
from paper_radar.domain.errors import SourceUnavailable
from paper_radar.domain.models import EnrichmentTarget, PaperRecord, ProviderRecordRejection
from paper_radar.ingestion.service import IngestionService
from paper_radar.sources.base import ProviderStreamItem

WINDOW_START = datetime(2026, 8, 9, tzinfo=UTC)
WINDOW_END = datetime(2026, 8, 13, tzinfo=UTC)
PUBLISHED_AT = datetime(2026, 8, 10, 9, tzinfo=UTC)
OBSERVED_AT = datetime(2026, 8, 13, 1, tzinfo=UTC)
ARXIV_ID = "2608.01234"
DOI = "10.5555/paper-radar.2026"
OPENALEX_ID = "W1234567890"
SEMANTIC_SCHOLAR_ID = "a" * 40


@dataclass(slots=True)
class StaticSource:
    name: str
    records: list[PaperRecord]
    failure: Exception | None = None
    retry_count: int = 0
    retry_count_increment: int = 0

    async def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]:
        assert (since, until) == (WINDOW_START, WINDOW_END)
        self.retry_count += self.retry_count_increment
        for record in self.records:
            yield record
        if self.failure is not None:
            raise self.failure


@dataclass(slots=True)
class StaticEnricher:
    name: str
    records: list[ProviderStreamItem]
    expected_arxiv_id: str | None = None
    failure: Exception | None = None
    retry_count: int = 0
    retry_count_increment: int = 0

    async def enrich(
        self,
        targets: Sequence[EnrichmentTarget],
    ) -> AsyncIterator[ProviderStreamItem]:
        self.retry_count += self.retry_count_increment
        if self.expected_arxiv_id is not None:
            assert any(target.arxiv_id == self.expected_arxiv_id for target in targets)
        for record in self.records:
            yield record
        if self.failure is not None:
            raise self.failure


def _session_factory(tmp_path: Path) -> tuple[sessionmaker[Session], Engine]:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'multi-source.sqlite').as_posix()}"
    upgrade_database(database_url)
    engine = create_engine(database_url)
    return create_session_factory(engine), engine


def _arxiv_record(
    *,
    title: str = "Deterministic Authorship Verification for Neural Text",
    abstract: str = "The authoritative arXiv abstract about authorship verification.",
    authors: list[str] | None = None,
    doi: str | None = DOI,
) -> PaperRecord:
    return PaperRecord(
        title=title,
        abstract=abstract,
        authors=authors if authors is not None else ["Ada Lovelace", "Alan Turing"],
        published_at=PUBLISHED_AT,
        updated_at=PUBLISHED_AT + timedelta(hours=2),
        arxiv_id=ARXIV_ID,
        arxiv_version=1,
        doi=doi,
        source_name="arxiv",
        source_record_id=f"{ARXIV_ID}v1",
        source_url=f"https://arxiv.org/abs/{ARXIV_ID}v1",
        pdf_url=f"https://arxiv.org/pdf/{ARXIV_ID}v1",
        categories=["cs.CL"],
        venue="arXiv",
        publication_status=PublicationStatus.PREPRINT,
    )


def _openalex_record(
    *,
    title: str = "Deterministic Authorship Verification for Neural Text",
    abstract: str = "The OpenAlex rendering of this paper's abstract.",
    authors: list[str] | None = None,
    arxiv_id: str | None = ARXIV_ID,
    doi: str | None = DOI,
    citation_count: int | None = 12,
) -> PaperRecord:
    external_ids = {"arxiv": arxiv_id} if arxiv_id is not None else {}
    return PaperRecord(
        title=title,
        abstract=abstract,
        authors=authors if authors is not None else ["Ada Lovelace", "Alan Turing"],
        published_at=PUBLISHED_AT,
        arxiv_id=arxiv_id,
        doi=doi,
        openalex_id=OPENALEX_ID,
        source_name="openalex",
        source_record_id=OPENALEX_ID,
        source_url=f"https://openalex.org/{OPENALEX_ID}",
        topics=["Natural Language Processing", "Authorship Attribution"],
        venue="Journal of Deterministic NLP",
        publication_status=PublicationStatus.PUBLISHED,
        external_ids=external_ids,
        citation_count=citation_count,
        reference_count=31,
    )


def _semantic_scholar_record(
    *,
    title: str = "Deterministic Authorship Verification for Neural Text",
    abstract: str = "The Semantic Scholar rendering of the abstract.",
    authors: list[str] | None = None,
    arxiv_id: str | None = ARXIV_ID,
    doi: str | None = DOI,
    citation_count: int | None = 9,
) -> PaperRecord:
    external_ids = {"ArXiv": arxiv_id} if arxiv_id is not None else {}
    return PaperRecord(
        title=title,
        abstract=abstract,
        authors=authors if authors is not None else ["Ada Lovelace", "Alan Turing"],
        published_at=PUBLISHED_AT,
        arxiv_id=arxiv_id,
        doi=doi,
        semantic_scholar_id=SEMANTIC_SCHOLAR_ID,
        source_name="semantic_scholar",
        source_record_id=SEMANTIC_SCHOLAR_ID,
        source_url=f"https://www.semanticscholar.org/paper/{SEMANTIC_SCHOLAR_ID}",
        topics=["Computer Science"],
        venue="Journal of Deterministic NLP",
        publication_status=PublicationStatus.PUBLISHED,
        external_ids=external_ids,
        citation_count=citation_count,
        influential_citation_count=2,
        reference_count=30,
    )


def _service(
    session_factory: sessionmaker[Session],
    *,
    sources: Sequence[StaticSource],
    enrichers: Sequence[StaticEnricher] = (),
) -> IngestionService:
    return IngestionService(
        sources=sources,
        enrichers=enrichers,
        session_factory=session_factory,
        clock=lambda: OBSERVED_AT,
    )


def _count(session: Session, model: type[object]) -> int:
    value = session.scalar(select(func.count()).select_from(model))
    assert value is not None
    return value


@pytest.mark.asyncio
async def test_same_arxiv_id_reconciles_all_three_providers_and_preserves_provenance(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    arxiv = _arxiv_record()
    openalex = _openalex_record()
    semantic_scholar = _semantic_scholar_record()
    service = _service(
        session_factory,
        sources=[StaticSource("arxiv", [arxiv])],
        enrichers=[
            StaticEnricher("openalex", [openalex], expected_arxiv_id=ARXIV_ID),
            StaticEnricher("semantic_scholar", [semantic_scholar], expected_arxiv_id=ARXIV_ID),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated, result.deduplicated) == (1, 2, 0)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        assert _count(session, PaperSource) == 3
        assert _count(session, ProviderObservation) == 3
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert paper.canonical_key == f"arxiv:{ARXIV_ID}"
        assert {identifier.namespace.value for identifier in paper.identifiers} == {
            "arxiv",
            "doi",
            "openalex",
            "semantic_scholar",
        }
        assert {source.source_name for source in paper.sources} == {
            "arxiv",
            "openalex",
            "semantic_scholar",
        }
    engine.dispose()


@pytest.mark.asyncio
async def test_exact_doi_reconciles_provider_records_without_arxiv_id(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    openalex = _openalex_record(arxiv_id=None)
    semantic_scholar = _semantic_scholar_record(arxiv_id=None)
    service = _service(
        session_factory,
        sources=[
            StaticSource("openalex", [openalex]),
            StaticSource("semantic_scholar", [semantic_scholar]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated) == (1, 1)
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert _count(session, Paper) == 1
        assert paper.canonical_key == f"doi:{DOI}"
        assert {source.source_name for source in paper.sources} == {
            "openalex",
            "semantic_scholar",
        }
    engine.dispose()


@pytest.mark.asyncio
async def test_arxiv_and_publisher_metadata_form_one_preprint_publication_record(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    arxiv = _arxiv_record()
    publisher = _openalex_record(
        title="Deterministic Authorship Verification for Neural Text: Journal Version",
        arxiv_id=None,
    ).model_copy(update={"published_at": PUBLISHED_AT + timedelta(days=30)})
    service = _service(
        session_factory,
        sources=[StaticSource("arxiv", [arxiv]), StaticSource("openalex", [publisher])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert _count(session, Paper) == 1
        assert paper.canonical_key == f"arxiv:{ARXIV_ID}"
        assert paper.published_at == PUBLISHED_AT
        assert paper.publication_status is PublicationStatus.PUBLISHED
        assert {source.source_name for source in paper.sources} == {"arxiv", "openalex"}
    engine.dispose()


@pytest.mark.asyncio
async def test_strict_title_author_year_fallback_reconciles_identifierless_records(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    first = PaperRecord(
        title="Style Transfer for Authorship Obfuscation",
        abstract="First catalog abstract.",
        authors=["Ada Lovelace", "Grace Hopper"],
        published_at=PUBLISHED_AT,
        source_name="catalog_a",
        source_record_id="catalog-a-101",
    )
    second = first.model_copy(
        update={
            "title": "Style Transfer for Authorship Obfuscation.",
            "abstract": "Second catalog abstract.",
            "source_name": "catalog_b",
            "source_record_id": "catalog-b-202",
        }
    )
    service = _service(
        session_factory,
        sources=[StaticSource("catalog_a", [first]), StaticSource("catalog_b", [second])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated) == (1, 1)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        assert _count(session, PaperSource) == 2
        fallback = session.scalar(
            select(ProviderObservation).where(
                ProviderObservation.reconciliation_method == "strict_title_author_year"
            )
        )
        assert fallback is not None
    engine.dispose()


@pytest.mark.asyncio
async def test_title_alone_never_merges_records_with_different_authors(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    first = PaperRecord(
        title="The Same Stylometry Paper Title",
        authors=["Ada Lovelace"],
        published_at=PUBLISHED_AT,
        source_name="catalog_a",
        source_record_id="a-1",
    )
    second = first.model_copy(
        update={
            "authors": ["Completely Different"],
            "source_name": "catalog_b",
            "source_record_id": "b-1",
        }
    )
    service = _service(
        session_factory,
        sources=[StaticSource("catalog_a", [first]), StaticSource("catalog_b", [second])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert result.inserted == 2
    with session_factory() as session:
        assert _count(session, Paper) == 2
        assert _count(session, PaperSource) == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_contradictory_exact_doi_is_rejected_and_persisted_without_corruption(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    accepted = _openalex_record(arxiv_id=None)
    contradictory = _semantic_scholar_record(
        title="Quantum Spectroscopy of Distant Galaxies",
        abstract="Unrelated astronomy metadata.",
        authors=["Different Researcher"],
        arxiv_id=None,
    )
    service = _service(
        session_factory,
        sources=[
            StaticSource("openalex", [accepted]),
            StaticSource("semantic_scholar", [contradictory]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.rejected, result.conflicts) == (1, 1, 1)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        assert _count(session, PaperSource) == 1
        assert _count(session, ProviderObservation) == 1
        paper = session.scalar(select(Paper))
        conflict = session.scalar(select(ReconciliationConflict))
        assert paper is not None
        assert conflict is not None
        assert paper.title == accepted.title
        assert [author.name for author in paper.authors] == accepted.authors
        assert conflict.conflict_type == "contradictory_identifier_metadata"
        assert conflict.incoming_identifiers["doi"] == DOI
        assert conflict.candidate_paper_ids == [paper.id]
        source_result = session.scalar(
            select(SourceRunResult).where(SourceRunResult.source_name == "semantic_scholar")
        )
        assert source_result is not None
        assert source_result.status == "SUCCESS"
        assert (source_result.rejected_count, source_result.conflict_count) == (1, 1)
    engine.dispose()


@pytest.mark.asyncio
async def test_extreme_exact_doi_title_conflict_is_rejected_without_author_evidence(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    accepted = _openalex_record(arxiv_id=None)
    contradictory = _semantic_scholar_record(
        title="Quantum Spectroscopy of Distant Galaxies",
        abstract="Unrelated astronomy metadata.",
        authors=[],
        arxiv_id=None,
    )
    service = _service(
        session_factory,
        sources=[
            StaticSource("openalex", [accepted]),
            StaticSource("semantic_scholar", [contradictory]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.rejected, result.conflicts) == (1, 1, 1)
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        conflict = session.scalar(select(ReconciliationConflict))
        assert paper is not None
        assert conflict is not None
        assert paper.title == accepted.title
        assert paper.abstract == accepted.abstract
        assert conflict.conflict_type == "contradictory_identifier_metadata"
        assert conflict.incoming_authors == []
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_failure_is_isolated_and_run_diagnostics_are_durable(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    failure = SourceUnavailable(
        "synthetic provider outage",
        source="semantic_scholar",
        status_code=503,
    )
    service = _service(
        session_factory,
        sources=[
            StaticSource("arxiv", [_arxiv_record()]),
            StaticSource(
                "semantic_scholar",
                [],
                failure=failure,
                retry_count_increment=2,
            ),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.PARTIAL_SUCCESS
    assert result.inserted == 1
    assert result.retry_count_by_source["semantic_scholar"] == 2
    assert "SourceUnavailable" in result.source_failures["semantic_scholar"]
    with session_factory() as session:
        assert _count(session, Paper) == 1
        run = session.get(IngestionRun, str(result.run_id))
        assert run is not None
        assert run.status == "PARTIAL_SUCCESS"
        assert (run.inserted_count, run.rejected_count, run.conflict_count) == (1, 0, 0)
        source_results = {
            item.source_name: item
            for item in session.scalars(
                select(SourceRunResult).where(
                    SourceRunResult.ingestion_run_id == str(result.run_id)
                )
            )
        }
        assert source_results["arxiv"].status == "SUCCESS"
        failed = source_results["semantic_scholar"]
        assert failed.status == "FAILED"
        assert failed.error_type == "SourceUnavailable"
        assert failed.retry_count == 2
        assert failed.http_status == 503
    engine.dispose()


@pytest.mark.asyncio
async def test_repeated_full_multi_provider_ingestion_is_idempotent_at_every_data_layer(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    service = _service(
        session_factory,
        sources=[StaticSource("arxiv", [_arxiv_record()])],
        enrichers=[
            StaticEnricher("openalex", [_openalex_record()], expected_arxiv_id=ARXIV_ID),
            StaticEnricher(
                "semantic_scholar",
                [_semantic_scholar_record()],
                expected_arxiv_id=ARXIV_ID,
            ),
        ],
    )

    first = await service.run(since=WINDOW_START, until=WINDOW_END)
    second = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert first.status is RunStatus.SUCCESS
    assert second.status is RunStatus.SUCCESS
    assert (second.inserted, second.updated, second.deduplicated) == (0, 0, 3)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        assert _count(session, PaperSource) == 3
        assert _count(session, PaperIdentifier) == 4
        assert _count(session, ProviderObservation) == 3
        assert _count(session, CitationObservation) == 2
        assert _count(session, IngestionRun) == 2
        assert _count(session, SourceRunResult) == 6
        second_source_results = {
            item.source_name: item
            for item in session.scalars(
                select(SourceRunResult).where(
                    SourceRunResult.ingestion_run_id == str(second.run_id)
                )
            )
        }
        citation_rows = session.execute(
            select(CitationObservation, PaperSource)
            .join(PaperSource, CitationObservation.paper_source_id == PaperSource.id)
            .order_by(PaperSource.source_name)
        ).all()
        assert len(citation_rows) == 2
        for citation, paper_source in citation_rows:
            latest_result = second_source_results[paper_source.source_name]
            assert citation.source_run_result_id == latest_result.id
            assert latest_result.started_at <= citation.observed_at
            assert latest_result.completed_at is not None
            assert citation.observed_at <= latest_result.completed_at
    engine.dispose()


@pytest.mark.asyncio
async def test_arxiv_abstract_is_canonical_while_external_abstract_remains_observable(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    arxiv = _arxiv_record()
    openalex = _openalex_record()
    service = _service(
        session_factory,
        sources=[StaticSource("arxiv", [arxiv]), StaticSource("openalex", [openalex])],
    )

    await service.run(since=WINDOW_START, until=WINDOW_END)

    with session_factory() as session:
        paper = session.scalar(select(Paper))
        external_observation = session.scalar(
            select(ProviderObservation)
            .join(PaperSource)
            .where(PaperSource.source_name == "openalex")
        )
        assert paper is not None
        assert external_observation is not None
        assert paper.abstract == arxiv.abstract
        assert external_observation.abstract == openalex.abstract
        assert external_observation.abstract != paper.abstract
    engine.dispose()


@pytest.mark.asyncio
async def test_citation_snapshots_are_added_only_when_a_provider_count_changes(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    enricher = StaticEnricher(
        "openalex",
        [_openalex_record(citation_count=12)],
        expected_arxiv_id=ARXIV_ID,
    )
    service = _service(
        session_factory,
        sources=[StaticSource("arxiv", [_arxiv_record()])],
        enrichers=[enricher],
    )

    await service.run(since=WINDOW_START, until=WINDOW_END)
    await service.run(since=WINDOW_START, until=WINDOW_END)
    with session_factory() as session:
        assert _count(session, CitationObservation) == 1
        assert _count(session, ProviderObservation) == 2

    enricher.records = [_openalex_record(citation_count=13)]
    await service.run(since=WINDOW_START, until=WINDOW_END)

    with session_factory() as session:
        snapshots = list(
            session.scalars(select(CitationObservation).order_by(CitationObservation.id))
        )
        assert [snapshot.citation_count for snapshot in snapshots] == [12, 13]
        assert _count(session, ProviderObservation) == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_shared_arxiv_identity_preserves_distinct_preprint_and_publisher_dois(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    published_doi = "10.5555/paper-radar.published.2026"
    service = _service(
        session_factory,
        sources=[
            StaticSource("arxiv", [_arxiv_record()]),
            StaticSource("openalex", [_openalex_record(doi=published_doi)]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated) == (1, 1)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        paper = session.scalar(select(Paper))
        assert paper is not None
        doi_values = {
            identifier.value
            for identifier in paper.identifiers
            if identifier.namespace.value == "doi"
        }
        assert doi_values == {DOI, published_doi}
        assert _count(session, ProviderObservation) == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_same_provider_correction_wins_while_observation_history_is_retained(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    original = _openalex_record(
        title="Authorship Verification: Preliminary Results",
        abstract="Preliminary abstract.",
        arxiv_id=None,
    ).model_copy(
        update={
            "published_at": PUBLISHED_AT - timedelta(days=1),
            "provider_updated_at": datetime(2026, 8, 11, tzinfo=UTC),
            "topics": ["Preliminary Topic"],
            "venue": "Uncorrected Venue",
        }
    )
    corrected = original.model_copy(
        update={
            "title": "Authorship Verification: Corrected Results",
            "abstract": "Corrected abstract.",
            "published_at": PUBLISHED_AT,
            "provider_updated_at": datetime(2026, 8, 12, tzinfo=UTC),
            "topics": ["Corrected Topic"],
            "venue": "Corrected Venue",
        }
    )
    service = _service(
        session_factory,
        sources=[StaticSource("openalex", [original, corrected])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert (result.inserted, result.updated) == (1, 1)
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert paper.title == corrected.title
        assert paper.abstract == corrected.abstract
        assert paper.published_at == corrected.published_at
        assert paper.topics == ["Corrected Topic"]
        assert paper.venue == "Corrected Venue"
        assert _count(session, ProviderObservation) == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_failure_after_commit_is_durable_partial_success(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    source = StaticSource(
        "arxiv",
        [_arxiv_record()],
        failure=SourceUnavailable(
            "synthetic failure after a result",
            source="arxiv",
            status_code=503,
        ),
        retry_count_increment=1,
    )
    service = _service(session_factory, sources=[source])

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.PARTIAL_SUCCESS
    assert result.retry_count_by_source == {"arxiv": 1}
    with session_factory() as session:
        source_result = session.scalar(
            select(SourceRunResult).where(SourceRunResult.ingestion_run_id == str(result.run_id))
        )
        assert source_result is not None
        assert source_result.status == "PARTIAL_SUCCESS"
        assert source_result.inserted_count == 1
        assert source_result.error_type == "SourceUnavailable"
        assert source_result.http_status == 503
        assert source_result.retry_count == 1
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_lookup_mismatch_is_durable_and_does_not_abort_enrichment(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    second_doi = "10.5555/paper-radar.second"
    bad_arxiv_id = "2608.99999"
    first_target = PaperRecord(
        title="First exact lookup target",
        authors=["Ada Example"],
        published_at=PUBLISHED_AT,
        arxiv_id=ARXIV_ID,
        source_name="catalog",
        source_record_id="catalog-arxiv",
    )
    second_target = PaperRecord(
        title="Second exact lookup target",
        authors=["Bob Example"],
        published_at=PUBLISHED_AT,
        arxiv_id=bad_arxiv_id,
        doi=second_doi,
        source_name="catalog",
        source_record_id="catalog-doi",
    )
    rejected_record = PaperRecord(
        canonical_id=f"arxiv:{ARXIV_ID}",
        title="Unrelated provider response",
        authors=["Mallory Example"],
        published_at=PUBLISHED_AT,
        arxiv_id=bad_arxiv_id,
        semantic_scholar_id="b" * 40,
        source_name="semantic_scholar",
        source_record_id="b" * 40,
        source_metadata={"external_ids": {"ArXiv": bad_arxiv_id}},
    )
    rejection = ProviderRecordRejection(
        record=rejected_record,
        target_canonical_id=f"arxiv:{ARXIV_ID}",
        requested_lookup=f"ARXIV:{ARXIV_ID}",
        conflict_type="provider_lookup_mismatch",
        message="Semantic Scholar batch response contains a mismatched arXiv ID",
        incoming_identifiers={
            "arxiv": bad_arxiv_id,
            "semantic_scholar": "b" * 40,
        },
        details={
            "lookup_namespace": "arxiv",
            "expected_value": ARXIV_ID,
            "returned_value": bad_arxiv_id,
            "raw_external_ids": {"ArXiv": bad_arxiv_id},
        },
    )
    valid_record = PaperRecord(
        canonical_id=f"arxiv:{bad_arxiv_id}",
        title=second_target.title,
        authors=second_target.authors,
        published_at=PUBLISHED_AT,
        arxiv_id=bad_arxiv_id,
        doi=second_doi,
        semantic_scholar_id="c" * 40,
        source_name="semantic_scholar",
        source_record_id="c" * 40,
    )
    service = _service(
        session_factory,
        sources=[StaticSource("catalog", [first_target, second_target])],
        enrichers=[StaticEnricher("semantic_scholar", [rejection, valid_record])],
    )

    first = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert first.status is RunStatus.SUCCESS
    assert first.source_failures == {}
    assert first.fetched_by_source == {"catalog": 2, "semantic_scholar": 2}
    assert (first.inserted, first.updated, first.rejected, first.conflicts) == (2, 1, 1, 1)
    with session_factory() as session:
        ingestion_run = session.get(IngestionRun, str(first.run_id))
        assert ingestion_run is not None
        assert ingestion_run.status == "SUCCESS"
        papers = list(session.scalars(select(Paper).order_by(Paper.id)))
        assert len(papers) == 2
        first_paper = next(paper for paper in papers if paper.canonical_key == f"arxiv:{ARXIV_ID}")
        second_paper = next(
            paper for paper in papers if paper.canonical_key == f"arxiv:{bad_arxiv_id}"
        )
        assert bad_arxiv_id not in {identifier.value for identifier in first_paper.identifiers}
        assert bad_arxiv_id in {identifier.value for identifier in second_paper.identifiers}
        assert "b" * 40 not in {
            source.source_record_id for paper in papers for source in paper.sources
        }
        conflict = session.scalar(select(ReconciliationConflict))
        assert conflict is not None
        assert conflict.conflict_type == "provider_lookup_mismatch"
        assert conflict.candidate_paper_ids == sorted([first_paper.id, second_paper.id])
        assert conflict.incoming_identifiers == {
            "arxiv": bad_arxiv_id,
            "semantic_scholar": "b" * 40,
        }
        assert conflict.details["requested_lookup"] == f"ARXIV:{ARXIV_ID}"
        assert conflict.details["target_canonical_id"] == f"arxiv:{ARXIV_ID}"
        assert conflict.details["raw_external_ids"] == {"ArXiv": bad_arxiv_id}
        source_result = session.scalar(
            select(SourceRunResult).where(
                SourceRunResult.ingestion_run_id == str(first.run_id),
                SourceRunResult.source_name == "semantic_scholar",
            )
        )
        assert source_result is not None
        assert source_result.status == "SUCCESS"
        assert source_result.error_type is None
        assert (source_result.fetched_count, source_result.updated_count) == (2, 1)
        assert (source_result.rejected_count, source_result.conflict_count) == (1, 1)
        assert conflict.source_run_result_id == source_result.id

    second = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert second.status is RunStatus.SUCCESS
    assert second.source_failures == {}
    with session_factory() as session:
        conflicts = list(session.scalars(select(ReconciliationConflict)))
        assert len(conflicts) == 1
        assert conflicts[0].occurrence_count == 2
    engine.dispose()


@pytest.mark.asyncio
async def test_retry_diagnostics_are_scoped_to_each_ingestion_run(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    source = StaticSource(
        "arxiv",
        [_arxiv_record()],
        retry_count_increment=1,
    )
    service = _service(session_factory, sources=[source])

    first = await service.run(since=WINDOW_START, until=WINDOW_END)
    second = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert first.retry_count_by_source == {"arxiv": 1}
    assert second.retry_count_by_source == {"arxiv": 1}
    with session_factory() as session:
        retry_counts = list(
            session.scalars(select(SourceRunResult.retry_count).order_by(SourceRunResult.id))
        )
        assert retry_counts == [1, 1]
    engine.dispose()


@pytest.mark.asyncio
async def test_conflicting_trusted_acl_identifiers_are_quarantined(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    first = _semantic_scholar_record().model_copy(update={"acl_id": "2026.acl-main.1"})
    contradictory = first.model_copy(update={"acl_id": "2026.acl-main.2"})
    service = _service(
        session_factory,
        sources=[StaticSource("semantic_scholar", [first, contradictory])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.rejected, result.conflicts) == (1, 1, 1)
    with session_factory() as session:
        paper = session.scalar(select(Paper))
        conflict = session.scalar(select(ReconciliationConflict))
        assert paper is not None
        assert conflict is not None
        acl_values = {
            identifier.value
            for identifier in paper.identifiers
            if identifier.namespace.value == "acl"
        }
        assert acl_values == {"2026.acl-main.1"}
        assert conflict.conflict_type == "conflicting_identifier_value"
        assert conflict.details["namespace_conflicts"] == {
            "acl": {
                "existing": ["2026.acl-main.1"],
                "incoming": "2026.acl-main.2",
            }
        }
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_cannot_persist_a_record_under_another_source_name(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    service = _service(
        session_factory,
        sources=[StaticSource("openalex", [_arxiv_record()])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.FAILED
    assert "SourceParseError" in result.source_failures["openalex"]
    with session_factory() as session:
        assert _count(session, Paper) == 0
        source_result = session.scalar(select(SourceRunResult))
        assert source_result is not None
        assert source_result.source_name == "openalex"
        assert source_result.status == "FAILED"
        assert source_result.error_type == "SourceParseError"
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_record_id_mismatches_are_quarantined(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    bad_openalex = _openalex_record().model_copy(update={"openalex_id": "W1234567891"})
    bad_semantic_scholar = _semantic_scholar_record().model_copy(
        update={"semantic_scholar_id": "b" * 40}
    )
    service = _service(
        session_factory,
        sources=[
            StaticSource("openalex", [bad_openalex]),
            StaticSource("semantic_scholar", [bad_semantic_scholar]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.rejected, result.conflicts) == (0, 2, 2)
    with session_factory() as session:
        assert _count(session, Paper) == 0
        conflicts = list(
            session.scalars(select(ReconciliationConflict).order_by(ReconciliationConflict.id))
        )
        assert [conflict.conflict_type for conflict in conflicts] == [
            "record_identifier_conflict",
            "record_identifier_conflict",
        ]
    engine.dispose()


@pytest.mark.asyncio
async def test_provider_owned_identifier_is_inferred_from_source_record_id(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    openalex = _openalex_record(
        title="OpenAlex-owned identifier record",
        authors=["Open Alex"],
        arxiv_id=None,
        doi=None,
    ).model_copy(update={"openalex_id": None, "external_ids": {}})
    semantic_scholar = _semantic_scholar_record(
        title="Semantic Scholar-owned identifier record",
        authors=["Semantic Scholar"],
        arxiv_id=None,
        doi=None,
    ).model_copy(update={"semantic_scholar_id": None, "external_ids": {}})
    service = _service(
        session_factory,
        sources=[
            StaticSource("openalex", [openalex]),
            StaticSource("semantic_scholar", [semantic_scholar]),
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert result.inserted == 2
    with session_factory() as session:
        canonical_keys = set(session.scalars(select(Paper.canonical_key)))
        identifiers = {
            (identifier.namespace.value, identifier.value)
            for identifier in session.scalars(select(PaperIdentifier))
        }
        assert canonical_keys == {
            f"openalex:{OPENALEX_ID}",
            f"semantic_scholar:{SEMANTIC_SCHOLAR_ID}",
        }
        assert identifiers == {
            ("openalex", OPENALEX_ID),
            ("semantic_scholar", SEMANTIC_SCHOLAR_ID),
        }
    engine.dispose()


@pytest.mark.asyncio
async def test_semantic_scholar_accepts_either_already_reconciled_doi_variant(
    tmp_path: Path,
) -> None:
    session_factory, engine = _session_factory(tmp_path)
    published_doi = "10.5555/paper-radar.published.2026"
    service = _service(
        session_factory,
        sources=[
            StaticSource("arxiv", [_arxiv_record()]),
            StaticSource("openalex", [_openalex_record(doi=published_doi)]),
        ],
        enrichers=[
            StaticEnricher(
                "semantic_scholar",
                [_semantic_scholar_record(doi=published_doi)],
                expected_arxiv_id=ARXIV_ID,
            )
        ],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated, result.rejected) == (1, 2, 0)
    with session_factory() as session:
        assert _count(session, Paper) == 1
        assert _count(session, PaperSource) == 3
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert {
            identifier.value
            for identifier in paper.identifiers
            if identifier.namespace.value == "doi"
        } == {DOI, published_doi}
    engine.dispose()


@pytest.mark.asyncio
async def test_late_exact_id_bridge_is_quarantined_as_a_durable_conflict(tmp_path: Path) -> None:
    session_factory, engine = _session_factory(tmp_path)
    bridge_doi = "10.5555/late-bridge.2026"
    arxiv_only = PaperRecord(
        title="Authorship Verification with Temporal Features",
        authors=["Ada Example"],
        published_at=PUBLISHED_AT,
        arxiv_id=ARXIV_ID,
        source_name="catalog_a",
        source_record_id="catalog-a-1",
    )
    doi_only = PaperRecord(
        title="A Separate Catalog Record Before Bridging",
        authors=["Bob Example"],
        published_at=PUBLISHED_AT,
        doi=bridge_doi,
        source_name="catalog_b",
        source_record_id="catalog-b-1",
    )
    s2_for_arxiv = PaperRecord(
        canonical_id=f"arxiv:{ARXIV_ID}",
        title=arxiv_only.title,
        authors=arxiv_only.authors,
        published_at=PUBLISHED_AT,
        arxiv_id=ARXIV_ID,
        semantic_scholar_id=SEMANTIC_SCHOLAR_ID,
        source_name="semantic_scholar",
        source_record_id=SEMANTIC_SCHOLAR_ID,
    )
    s2_for_doi = PaperRecord(
        canonical_id=f"doi:{bridge_doi}",
        title=doi_only.title,
        authors=doi_only.authors,
        published_at=PUBLISHED_AT,
        doi=bridge_doi,
        semantic_scholar_id=SEMANTIC_SCHOLAR_ID,
        source_name="semantic_scholar",
        source_record_id=SEMANTIC_SCHOLAR_ID,
    )
    service = _service(
        session_factory,
        sources=[
            StaticSource("catalog_a", [arxiv_only]),
            StaticSource("catalog_b", [doi_only]),
        ],
        enrichers=[StaticEnricher("semantic_scholar", [s2_for_arxiv, s2_for_doi])],
    )

    result = await service.run(since=WINDOW_START, until=WINDOW_END)

    assert result.status is RunStatus.SUCCESS
    assert (result.inserted, result.updated, result.rejected, result.conflicts) == (2, 1, 1, 1)
    with session_factory() as session:
        assert _count(session, Paper) == 2
        conflict = session.scalar(select(ReconciliationConflict))
        assert conflict is not None
        assert conflict.conflict_type == "identifier_mapping_conflict"
        assert len(conflict.candidate_paper_ids) == 2
    engine.dispose()
