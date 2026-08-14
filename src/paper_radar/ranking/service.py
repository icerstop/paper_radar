"""Application service for durable, deterministic lexical ranking runs."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, sessionmaker

from paper_radar.db.models import Paper, PaperScore, RankingRun
from paper_radar.domain.enums import PaperStatus
from paper_radar.domain.scoring import LexicalScoreResult, ScoreReason, TopicProfile
from paper_radar.ranking.lexical import LEXICAL_ALGORITHM_VERSION, LexicalScorer

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]
UuidFactory = Callable[[], UUID]

_UNSCORABLE_STATUSES = frozenset(
    {
        PaperStatus.DISCOVERED,
        PaperStatus.FAILED_RETRYABLE,
        PaperStatus.FAILED_PERMANENT,
    }
)
_PROMOTABLE_STATUSES = frozenset({PaperStatus.NORMALIZED, PaperStatus.ENRICHED})


class RankingScorer(Protocol):
    """Structural boundary for a deterministic, profile-backed scorer."""

    profile: TopicProfile

    def score_fields(
        self,
        *,
        title: str,
        abstract: str | None = None,
        categories: Sequence[str] = (),
        topics: Sequence[str] = (),
    ) -> LexicalScoreResult: ...


@dataclass(frozen=True, slots=True)
class RankedPaper:
    """One display-ready result from a persisted ranking run."""

    paper_id: int
    canonical_key: str
    title: str
    recency_at: datetime
    score: int
    raw_score: int
    positive_total: int
    negative_total: int
    input_hash: str
    reasons: tuple[ScoreReason, ...]


@dataclass(frozen=True, slots=True)
class RankingRunResult:
    """Successful ranking outcome suitable for concise CLI rendering."""

    run_id: UUID
    profile_name: str
    profile_version: str
    algorithm_version: str
    config_hash: str
    window_start: datetime
    window_end: datetime
    started_at: datetime
    completed_at: datetime
    eligible_count: int
    scored_count: int
    ranked_papers: tuple[RankedPaper, ...]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def ranking_config_hash(
    profile: TopicProfile,
    *,
    algorithm_version: str = LEXICAL_ALGORITHM_VERSION,
) -> str:
    """Hash the complete normalized scoring configuration and algorithm version."""

    payload = {
        "algorithm_version": algorithm_version,
        "profile": profile.model_dump(mode="json"),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _paper_recency(paper: Paper) -> datetime:
    """Return the newest scholarly timestamp, falling back to observation time."""

    scholarly_timestamps = tuple(
        value for value in (paper.published_at, paper.updated_at) if value is not None
    )
    if scholarly_timestamps:
        return max(scholarly_timestamps)
    return paper.last_seen_at


def _reason_payload(result: LexicalScoreResult) -> list[dict[str, object]]:
    return [reason.model_dump(mode="json") for reason in result.reasons]


def _feature_payload(
    result: LexicalScoreResult,
    *,
    paper: Paper,
    recency_at: datetime,
) -> dict[str, object]:
    return {
        "algorithm_version": result.algorithm_version,
        "canonical_key": paper.canonical_key,
        "negative_total": result.negative_total,
        "positive_total": result.positive_total,
        "profile_name": result.profile_name,
        "profile_version": result.profile_version,
        "raw_score": result.raw_score,
        "recency_at": recency_at.isoformat(),
        "title": paper.title,
    }


class RankingService:
    """Create immutable historical score runs over a recent half-open window."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        scorer: RankingScorer | None = None,
        clock: Clock = _utc_now,
        uuid_factory: UuidFactory = uuid4,
    ) -> None:
        self._session_factory = session_factory
        self._scorer = scorer or LexicalScorer()
        self._clock = clock
        self._uuid_factory = uuid_factory

    def run(self, *, since: datetime, until: datetime) -> RankingRunResult:
        """Score eligible papers and persist an all-or-nothing historical run.

        A paper is eligible when either its publication or update timestamp is in
        the half-open interval. ``last_seen_at`` is used only when both scholarly
        timestamps are unavailable.
        """

        window_start = _aware_utc(since, field_name="since")
        window_end = _aware_utc(until, field_name="until")
        if window_start >= window_end:
            raise ValueError("since must be earlier than until")

        started_at = _aware_utc(self._clock(), field_name="clock result")
        run_id = self._uuid_factory()
        profile = self._scorer.profile
        algorithm_version = LEXICAL_ALGORITHM_VERSION
        config_hash = ranking_config_hash(profile, algorithm_version=algorithm_version)

        with self._session_factory.begin() as session:
            session.add(
                RankingRun(
                    id=str(run_id),
                    profile_name=profile.profile_name,
                    profile_version=profile.profile_version,
                    algorithm_version=algorithm_version,
                    config_hash=config_hash,
                    window_start=window_start,
                    window_end=window_end,
                    started_at=started_at,
                    completed_at=None,
                    status="RUNNING",
                    eligible_count=0,
                    scored_count=0,
                )
            )

        try:
            ranked_papers, completed_at = self._score_and_complete_run(
                run_id=run_id,
                profile=profile,
                algorithm_version=algorithm_version,
                window_start=window_start,
                window_end=window_end,
                started_at=started_at,
            )
        except Exception as exc:
            try:
                self._mark_failed(
                    run_id=run_id,
                    started_at=started_at,
                    error=exc,
                )
            except Exception:
                logger.exception(
                    "Could not persist failed ranking-run state",
                    extra={"run_id": str(run_id), "operation": "rank"},
                )
            raise

        eligible_count = len(ranked_papers)
        logger.info(
            "Completed deterministic ranking run",
            extra={
                "run_id": str(run_id),
                "operation": "rank",
                "status": "SUCCESS",
                "scored_count": eligible_count,
            },
        )
        return RankingRunResult(
            run_id=run_id,
            profile_name=profile.profile_name,
            profile_version=profile.profile_version,
            algorithm_version=algorithm_version,
            config_hash=config_hash,
            window_start=window_start,
            window_end=window_end,
            started_at=started_at,
            completed_at=completed_at,
            eligible_count=eligible_count,
            scored_count=eligible_count,
            ranked_papers=ranked_papers,
        )

    def _score_and_complete_run(
        self,
        *,
        run_id: UUID,
        profile: TopicProfile,
        algorithm_version: str,
        window_start: datetime,
        window_end: datetime,
        started_at: datetime,
    ) -> tuple[tuple[RankedPaper, ...], datetime]:
        published_in_window = and_(
            Paper.published_at.is_not(None),
            Paper.published_at >= window_start,
            Paper.published_at < window_end,
        )
        updated_in_window = and_(
            Paper.updated_at.is_not(None),
            Paper.updated_at >= window_start,
            Paper.updated_at < window_end,
        )
        observed_in_window = and_(
            Paper.published_at.is_(None),
            Paper.updated_at.is_(None),
            Paper.last_seen_at >= window_start,
            Paper.last_seen_at < window_end,
        )
        statement = (
            select(Paper)
            .where(
                or_(published_in_window, updated_in_window, observed_in_window),
                ~Paper.status.in_(_UNSCORABLE_STATUSES),
            )
            .order_by(Paper.id.asc())
        )

        ranked: list[RankedPaper] = []
        with self._session_factory.begin() as session:
            run = session.get(RankingRun, str(run_id))
            if run is None:
                raise RuntimeError(f"ranking run {run_id} disappeared before scoring")
            papers = list(session.scalars(statement))
            run.eligible_count = len(papers)
            for paper in papers:
                recency_at = _paper_recency(paper)
                score = self._scorer.score_fields(
                    title=paper.title,
                    abstract=paper.abstract,
                    categories=paper.categories,
                    topics=paper.topics,
                )
                self._validate_score_version(
                    score,
                    profile=profile,
                    algorithm_version=algorithm_version,
                )
                session.add(
                    PaperScore(
                        ranking_run_id=str(run_id),
                        paper_id=paper.id,
                        score_type=score.score_type,
                        score_value=float(score.score),
                        reasons=_reason_payload(score),
                        features=_feature_payload(score, paper=paper, recency_at=recency_at),
                        input_hash=score.input_hash,
                        created_at=started_at,
                    )
                )
                if paper.status in _PROMOTABLE_STATUSES:
                    paper.status = PaperStatus.SCORED
                ranked.append(
                    RankedPaper(
                        paper_id=paper.id,
                        canonical_key=paper.canonical_key,
                        title=paper.title,
                        recency_at=recency_at,
                        score=score.score,
                        raw_score=score.raw_score,
                        positive_total=score.positive_total,
                        negative_total=score.negative_total,
                        input_hash=score.input_hash,
                        reasons=score.reasons,
                    )
                )

            completed_at = max(
                started_at,
                _aware_utc(self._clock(), field_name="clock result"),
            )
            run.status = "SUCCESS"
            run.scored_count = len(ranked)
            run.completed_at = completed_at

        ordered = tuple(
            sorted(
                ranked, key=lambda item: (-item.score, -item.recency_at.timestamp(), item.paper_id)
            )
        )
        return ordered, completed_at

    @staticmethod
    def _validate_score_version(
        result: LexicalScoreResult,
        *,
        profile: TopicProfile,
        algorithm_version: str,
    ) -> None:
        if (
            result.profile_name != profile.profile_name
            or result.profile_version != profile.profile_version
            or result.algorithm_version != algorithm_version
        ):
            raise ValueError("scorer result version does not match the ranking-run configuration")

    def _mark_failed(
        self,
        *,
        run_id: UUID,
        started_at: datetime,
        error: Exception,
    ) -> None:
        try:
            failed_at = _aware_utc(self._clock(), field_name="clock result")
        except Exception:
            failed_at = _utc_now()
        completed_at = max(started_at, failed_at)
        with self._session_factory.begin() as session:
            run = session.get(RankingRun, str(run_id))
            if run is None:
                raise RuntimeError(f"ranking run {run_id} disappeared after failure") from error
            run.status = "FAILED"
            run.scored_count = 0
            run.completed_at = completed_at
            run.error_type = type(error).__name__
            run.error_message = str(error)

        logger.error(
            "Deterministic ranking run failed",
            extra={
                "run_id": str(run_id),
                "operation": "rank",
                "status": "FAILED",
            },
            exc_info=(type(error), error, error.__traceback__),
        )


__all__ = [
    "RankedPaper",
    "RankingRunResult",
    "RankingScorer",
    "RankingService",
    "ranking_config_hash",
]
