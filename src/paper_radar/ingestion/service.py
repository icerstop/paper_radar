"""Failure-isolated multi-source discovery, enrichment, and reconciliation."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy.orm import Session, sessionmaker

from paper_radar.db.repositories import (
    ConflictRepository,
    IdentityConflictError,
    IngestionRunRepository,
    PaperRepository,
)
from paper_radar.domain.enums import RunStatus, UpsertAction
from paper_radar.domain.errors import SourceParseError, SourceRateLimited
from paper_radar.domain.models import IngestionRunResult, PaperRecord, ProviderRecordRejection
from paper_radar.sources.base import PaperEnricher, PaperSource, ProviderStreamItem

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class _ProviderState:
    name: str
    source_result_id: int
    started_at: datetime
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    deduplicated: int = 0
    rejected: int = 0
    conflicts: int = 0
    error: Exception | None = None
    phases: list[str] = field(default_factory=list)
    retry_count_started: int = 0

    @property
    def processed(self) -> int:
        return self.inserted + self.updated + self.deduplicated


class IngestionService:
    """Persist provider successes independently while retaining run diagnostics."""

    def __init__(
        self,
        *,
        sources: Sequence[PaperSource],
        session_factory: sessionmaker[Session],
        enrichers: Sequence[PaperEnricher] = (),
        clock: Clock = _utc_now,
    ) -> None:
        self._assert_unique_phase_names(sources, phase="discovery")
        self._assert_unique_phase_names(enrichers, phase="enrichment")
        self._sources = tuple(sources)
        self._enrichers = tuple(enrichers)
        self._session_factory = session_factory
        self._clock = clock

    @staticmethod
    def _assert_unique_phase_names(
        providers: Sequence[PaperSource] | Sequence[PaperEnricher],
        *,
        phase: str,
    ) -> None:
        names = [provider.name.strip().casefold() for provider in providers]
        if any(not name for name in names):
            raise ValueError(f"{phase} provider names must not be blank")
        if len(set(names)) != len(names):
            raise ValueError(f"provider names must be unique within the {phase} phase")

    async def run(self, *, since: datetime, until: datetime) -> IngestionRunResult:
        """Discover, then enrich recent papers, committing each record independently."""

        since_utc = self._aware_utc(since, field_name="since")
        until_utc = self._aware_utc(until, field_name="until")
        if since_utc >= until_utc:
            raise ValueError("since must be earlier than until")

        run_id = uuid4()
        started_at = self._now()
        providers: list[PaperSource | PaperEnricher] = list(self._sources)
        providers.extend(self._enrichers)
        provider_names = tuple(
            dict.fromkeys(provider.name.strip().casefold() for provider in providers)
        )
        states = self._start_run(
            run_id=run_id,
            since=since_utc,
            until=until_utc,
            started_at=started_at,
            provider_names=provider_names,
        )
        for state in states.values():
            state.retry_count_started = self._provider_retry_count(state.name, providers)

        if not provider_names:
            completed_at = max(started_at, self._now())
            self._finish_run(
                run_id=run_id,
                states=states,
                providers=(),
                completed_at=completed_at,
                status=RunStatus.FAILED,
            )
            return IngestionRunResult(
                run_id=run_id,
                fetched_by_source={},
                source_failures={"ingestion": "no paper providers are configured"},
                started_at=started_at,
                completed_at=completed_at,
                status=RunStatus.FAILED,
            )

        for source in self._sources:
            state = states[source.name.strip().casefold()]
            state.phases.append("discovery")
            await self._run_provider_stream(
                state=state,
                records=source.fetch_recent(since=since_utc, until=until_utc),
                run_id=run_id,
                phase="discovery",
            )

        try:
            with self._session_factory() as session:
                targets = PaperRepository(session).enrichment_targets(
                    since=since_utc,
                    until=until_utc,
                )
        except Exception as exc:
            logger.exception(
                "Could not prepare enrichment targets",
                extra={"run_id": str(run_id), "operation": "enrichment_targets"},
            )
            for enricher in self._enrichers:
                state = states[enricher.name.strip().casefold()]
                if state.error is None:
                    state.error = exc
        else:
            for enricher in self._enrichers:
                state = states[enricher.name.strip().casefold()]
                state.phases.append("enrichment")
                if state.error is not None:
                    continue
                await self._run_provider_stream(
                    state=state,
                    records=enricher.enrich(targets),
                    run_id=run_id,
                    phase="enrichment",
                )

        inserted = sum(state.inserted for state in states.values())
        updated = sum(state.updated for state in states.values())
        deduplicated = sum(state.deduplicated for state in states.values())
        rejected = sum(state.rejected for state in states.values())
        conflicts = sum(state.conflicts for state in states.values())
        processed = inserted + updated + deduplicated
        failures = {
            state.name: f"{type(state.error).__name__}: {state.error}"
            for state in states.values()
            if state.error is not None
        }
        completed_provider_count = sum(state.error is None for state in states.values())
        if failures:
            status = (
                RunStatus.PARTIAL_SUCCESS
                if completed_provider_count > 0 or processed > 0
                else RunStatus.FAILED
            )
        else:
            status = RunStatus.SUCCESS

        completed_at = max(started_at, self._now())
        self._finish_run(
            run_id=run_id,
            states=states,
            providers=providers,
            completed_at=completed_at,
            status=status,
        )
        result = IngestionRunResult(
            run_id=run_id,
            fetched_by_source={name: state.fetched for name, state in states.items()},
            inserted=inserted,
            updated=updated,
            deduplicated=deduplicated,
            rejected=rejected,
            conflicts=conflicts,
            retry_count_by_source={
                name: self._run_retry_count(state, providers) for name, state in states.items()
            },
            source_failures=failures,
            started_at=started_at,
            completed_at=completed_at,
            status=status,
        )
        logger.info(
            "Completed ingestion run",
            extra={
                "run_id": str(run_id),
                "operation": "ingest",
                "status": status.value,
                "conflict_count": conflicts,
            },
        )
        return result

    async def _run_provider_stream(
        self,
        *,
        state: _ProviderState,
        records: AsyncIterator[ProviderStreamItem],
        run_id: UUID,
        phase: str,
    ) -> None:
        logger.info(
            "Starting provider phase",
            extra={
                "run_id": str(run_id),
                "source": state.name,
                "operation": phase,
            },
        )
        try:
            async for item in records:
                state.fetched += 1
                if isinstance(item, ProviderRecordRejection):
                    self._persist_rejection(rejection=item, state=state, run_id=run_id)
                else:
                    self._persist_record(record=item, state=state, run_id=run_id)
        except Exception as exc:
            state.error = exc
            logger.error(
                "Paper provider phase failed",
                extra={
                    "run_id": str(run_id),
                    "source": state.name,
                    "operation": phase,
                    "status": "failed",
                },
                exc_info=True,
            )

    def _persist_rejection(
        self,
        *,
        rejection: ProviderRecordRejection,
        state: _ProviderState,
        run_id: UUID,
    ) -> None:
        record_source = rejection.record.source_name.strip().casefold()
        if record_source != state.name:
            raise SourceParseError(
                f"provider {state.name!r} rejected a record labelled {record_source!r}",
                source=state.name,
            )
        seen_at = self._now()
        with self._session_factory.begin() as session:
            ConflictRepository(session).record_provider_rejection(
                rejection=rejection,
                seen_at=seen_at,
                source_run_result_id=state.source_result_id,
            )
        state.rejected += 1
        state.conflicts += 1
        logger.warning(
            "Quarantined contradictory provider response",
            extra={
                "run_id": str(run_id),
                "source": state.name,
                "source_record_id": rejection.record.source_record_id,
                "operation": "reconcile",
                "status": rejection.conflict_type,
            },
        )

    def _persist_record(
        self,
        *,
        record: PaperRecord,
        state: _ProviderState,
        run_id: UUID,
    ) -> None:
        record_source = record.source_name.strip().casefold()
        if record_source != state.name:
            raise SourceParseError(
                f"provider {state.name!r} yielded a record labelled {record_source!r}",
                source=state.name,
            )
        seen_at = self._now()
        try:
            with self._session_factory.begin() as session:
                outcome = PaperRepository(session).upsert(
                    record,
                    seen_at=seen_at,
                    source_run_result_id=state.source_result_id,
                )
        except IdentityConflictError as exc:
            with self._session_factory.begin() as session:
                ConflictRepository(session).record(
                    record=record,
                    error=exc,
                    seen_at=seen_at,
                    source_run_result_id=state.source_result_id,
                )
            state.rejected += 1
            state.conflicts += 1
            logger.warning(
                "Rejected contradictory provider record",
                extra={
                    "run_id": str(run_id),
                    "source": state.name,
                    "source_record_id": record.source_record_id,
                    "operation": "reconcile",
                    "status": exc.conflict_type,
                },
            )
            return

        if outcome.action is UpsertAction.INSERTED:
            state.inserted += 1
        elif outcome.action is UpsertAction.UPDATED:
            state.updated += 1
        else:
            state.deduplicated += 1
        logger.info(
            "Persisted provider metadata",
            extra={
                "run_id": str(run_id),
                "source": state.name,
                "paper_id": outcome.paper_id,
                "operation": "upsert",
                "status": outcome.action.value,
                "reconciliation_method": outcome.reconciliation_method,
            },
        )

    def _start_run(
        self,
        *,
        run_id: UUID,
        since: datetime,
        until: datetime,
        started_at: datetime,
        provider_names: tuple[str, ...],
    ) -> dict[str, _ProviderState]:
        states: dict[str, _ProviderState] = {}
        with self._session_factory.begin() as session:
            repository = IngestionRunRepository(session)
            repository.start(
                run_id=run_id,
                since=since,
                until=until,
                started_at=started_at,
            )
            for name in provider_names:
                source_result_id = repository.start_source(
                    run_id=run_id,
                    source_name=name,
                    started_at=started_at,
                )
                states[name] = _ProviderState(
                    name=name,
                    source_result_id=source_result_id,
                    started_at=started_at,
                )
        return states

    def _finish_run(
        self,
        *,
        run_id: UUID,
        states: dict[str, _ProviderState],
        providers: Sequence[PaperSource | PaperEnricher],
        completed_at: datetime,
        status: RunStatus,
    ) -> None:
        with self._session_factory.begin() as session:
            repository = IngestionRunRepository(session)
            for state in states.values():
                if state.error is not None and (
                    state.processed > 0 or state.rejected > 0 or state.conflicts > 0
                ):
                    provider_status = "PARTIAL_SUCCESS"
                elif isinstance(state.error, SourceRateLimited):
                    provider_status = "RATE_LIMITED"
                elif state.error is not None:
                    provider_status = "FAILED"
                else:
                    provider_status = "SUCCESS"
                repository.finish_source(
                    source_result_id=state.source_result_id,
                    completed_at=completed_at,
                    status=provider_status,
                    fetched=state.fetched,
                    inserted=state.inserted,
                    updated=state.updated,
                    deduplicated=state.deduplicated,
                    rejected=state.rejected,
                    conflicts=state.conflicts,
                    retry_count=self._run_retry_count(state, providers),
                    error=state.error,
                    diagnostics={"phases": list(state.phases)},
                )
            repository.finish(
                run_id=run_id,
                completed_at=completed_at,
                status=status,
                inserted=sum(state.inserted for state in states.values()),
                updated=sum(state.updated for state in states.values()),
                deduplicated=sum(state.deduplicated for state in states.values()),
                rejected=sum(state.rejected for state in states.values()),
                conflicts=sum(state.conflicts for state in states.values()),
            )

    @staticmethod
    def _provider_retry_count(
        name: str,
        providers: Sequence[PaperSource | PaperEnricher],
    ) -> int:
        counts: list[int] = []
        seen_objects: set[int] = set()
        for provider in providers:
            if provider.name.strip().casefold() != name or id(provider) in seen_objects:
                continue
            seen_objects.add(id(provider))
            value = getattr(provider, "retry_count", 0)
            if isinstance(value, int) and value >= 0:
                counts.append(value)
        return sum(counts)

    @classmethod
    def _run_retry_count(
        cls,
        state: _ProviderState,
        providers: Sequence[PaperSource | PaperEnricher],
    ) -> int:
        """Return retries performed during this run, not adapter lifetime totals."""

        current = cls._provider_retry_count(state.name, providers)
        return max(0, current - state.retry_count_started)

    def _now(self) -> datetime:
        return self._aware_utc(self._clock(), field_name="clock result")

    @staticmethod
    def _aware_utc(value: datetime, *, field_name: str) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field_name} must be timezone-aware")
        return value.astimezone(UTC)


__all__ = ["IngestionService"]
