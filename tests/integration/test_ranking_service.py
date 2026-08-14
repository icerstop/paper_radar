from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import func, select

from paper_radar.db.models import Paper, PaperScore, RankingRun
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.enums import PaperStatus, PublicationStatus
from paper_radar.domain.scoring import LexicalScoreResult, TopicProfile
from paper_radar.ranking import LexicalScorer, load_topic_profile
from paper_radar.ranking.service import RankingService

WINDOW_START = datetime(2026, 8, 1, tzinfo=UTC)
WINDOW_END = datetime(2026, 8, 8, tzinfo=UTC)
RUN_AT = datetime(2026, 8, 9, 12, tzinfo=UTC)
RUN_ID_1 = UUID("00000000-0000-0000-0000-000000000001")
RUN_ID_2 = UUID("00000000-0000-0000-0000-000000000002")


def _database_url(tmp_path: Path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'ranking.sqlite').as_posix()}"


def _paper(
    *,
    key: str,
    published_at: datetime | None,
    updated_at: datetime | None = None,
    last_seen_at: datetime | None = None,
    status: PaperStatus = PaperStatus.NORMALIZED,
    title: str = "Authorship Verification",
) -> Paper:
    observed_at = last_seen_at or published_at or updated_at or WINDOW_START
    return Paper(
        canonical_key=key,
        title=title,
        normalized_title=title.casefold(),
        abstract="A deterministic stylometry study.",
        categories=["cs.CL"],
        topics=["Natural Language Processing"],
        published_at=published_at,
        updated_at=updated_at,
        venue="Test Venue",
        publication_status=PublicationStatus.PREPRINT,
        status=status,
        created_at=observed_at,
        last_seen_at=observed_at,
    )


def test_ranking_persists_explanations_and_orders_score_recency_then_id(
    tmp_path: Path,
) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)

    with session_factory.begin() as session:
        published = _paper(
            key="arxiv:published",
            published_at=WINDOW_START + timedelta(days=2),
        )
        updated_fallback = _paper(
            key="doi:updated",
            published_at=None,
            updated_at=WINDOW_START + timedelta(days=3),
            status=PaperStatus.QUEUED,
        )
        seen_fallback = _paper(
            key="openalex:seen",
            published_at=None,
            last_seen_at=WINDOW_START + timedelta(days=3),
            status=PaperStatus.ENRICHED,
        )
        at_exclusive_end = _paper(
            key="arxiv:end",
            published_at=WINDOW_END,
        )
        old_publication_with_recent_update = _paper(
            key="arxiv:old",
            published_at=WINDOW_START - timedelta(days=1),
            updated_at=WINDOW_START + timedelta(days=4),
        )
        session.add_all(
            [
                published,
                updated_fallback,
                seen_fallback,
                at_exclusive_end,
                old_publication_with_recent_update,
            ]
        )
        session.flush()
        expected_order = (
            old_publication_with_recent_update.id,
            updated_fallback.id,
            seen_fallback.id,
            published.id,
        )
        published_id = published.id
        updated_id = updated_fallback.id
        seen_id = seen_fallback.id
        old_updated_id = old_publication_with_recent_update.id

    result = RankingService(
        session_factory=session_factory,
        clock=lambda: RUN_AT,
        uuid_factory=lambda: RUN_ID_1,
    ).run(since=WINDOW_START, until=WINDOW_END)

    assert result.run_id == RUN_ID_1
    assert result.eligible_count == result.scored_count == 4
    assert tuple(item.paper_id for item in result.ranked_papers) == expected_order
    assert all(item.score > 0 for item in result.ranked_papers)
    assert all(item.reasons for item in result.ranked_papers)

    with session_factory() as session:
        run = session.get(RankingRun, str(RUN_ID_1))
        assert run is not None
        assert run.status == "SUCCESS"
        assert run.eligible_count == run.scored_count == 4
        assert len(run.config_hash) == 64
        scores = list(
            session.scalars(
                select(PaperScore)
                .where(PaperScore.ranking_run_id == str(RUN_ID_1))
                .order_by(PaperScore.paper_id)
            )
        )
        assert len(scores) == 4
        assert scores[0].reasons[0]["contribution"] > 0
        assert scores[0].features["raw_score"] >= scores[0].score_value
        assert scores[0].features["profile_version"] == "1.1.0"
        assert scores[0].features["recency_at"] == (WINDOW_START + timedelta(days=2)).isoformat()
        assert len(scores[0].input_hash) == 64
        persisted_published = session.get(Paper, published_id)
        persisted_updated = session.get(Paper, updated_id)
        persisted_seen = session.get(Paper, seen_id)
        persisted_old_updated = session.get(Paper, old_updated_id)
        assert persisted_published is not None
        assert persisted_updated is not None
        assert persisted_seen is not None
        assert persisted_old_updated is not None
        assert persisted_published.status is PaperStatus.SCORED
        assert persisted_updated.status is PaperStatus.QUEUED
        assert persisted_seen.status is PaperStatus.SCORED
        assert persisted_old_updated.status is PaperStatus.SCORED

    engine.dispose()


def test_repeated_ranking_retains_history_with_reproducible_payloads(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    run_ids = iter((RUN_ID_1, RUN_ID_2))

    with session_factory.begin() as session:
        session.add(
            _paper(
                key="arxiv:repeatable",
                published_at=WINDOW_START + timedelta(days=1),
                title="Robust Detection of LLM-Generated Text Under Paraphrasing",
            )
        )

    service = RankingService(
        session_factory=session_factory,
        clock=lambda: RUN_AT,
        uuid_factory=lambda: next(run_ids),
    )
    first = service.run(since=WINDOW_START, until=WINDOW_END)
    second = service.run(since=WINDOW_START, until=WINDOW_END)

    assert first.config_hash == second.config_hash
    assert first.ranked_papers[0].score == second.ranked_papers[0].score
    assert first.ranked_papers[0].reasons == second.ranked_papers[0].reasons
    assert first.ranked_papers[0].input_hash == second.ranked_papers[0].input_hash

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(RankingRun)) == 2
        assert session.scalar(select(func.count()).select_from(PaperScore)) == 2
        scores = list(session.scalars(select(PaperScore).order_by(PaperScore.ranking_run_id)))
        assert scores[0].score_value == scores[1].score_value
        assert scores[0].reasons == scores[1].reasons
        assert scores[0].features == scores[1].features
        assert scores[0].input_hash == scores[1].input_hash

    engine.dispose()


class FailingScorer:
    profile: TopicProfile = load_topic_profile()

    def score_fields(
        self,
        *,
        title: str,
        abstract: str | None = None,
        categories: Sequence[str] = (),
        topics: Sequence[str] = (),
    ) -> LexicalScoreResult:
        del title, abstract, categories, topics
        raise RuntimeError("deliberate scoring failure")


def test_failed_scoring_is_durable_and_does_not_leave_partial_scores(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    with session_factory.begin() as session:
        session.add(
            _paper(
                key="arxiv:failure",
                published_at=WINDOW_START + timedelta(days=1),
            )
        )

    service = RankingService(
        session_factory=session_factory,
        scorer=FailingScorer(),
        clock=lambda: RUN_AT,
        uuid_factory=lambda: RUN_ID_1,
    )
    with pytest.raises(RuntimeError, match="deliberate scoring failure"):
        service.run(since=WINDOW_START, until=WINDOW_END)

    with session_factory() as session:
        run = session.get(RankingRun, str(RUN_ID_1))
        assert run is not None
        assert run.status == "FAILED"
        assert run.completed_at == RUN_AT
        assert run.scored_count == 0
        assert run.error_type == "RuntimeError"
        assert run.error_message == "deliberate scoring failure"
        assert session.scalar(select(func.count()).select_from(PaperScore)) == 0
        paper = session.scalar(select(Paper))
        assert paper is not None
        assert paper.status is PaperStatus.NORMALIZED

    engine.dispose()


@pytest.mark.parametrize(
    ("since", "until", "message"),
    [
        (WINDOW_START.replace(tzinfo=None), WINDOW_END, "since must be timezone-aware"),
        (WINDOW_START, WINDOW_END.replace(tzinfo=None), "until must be timezone-aware"),
        (WINDOW_END, WINDOW_START, "since must be earlier than until"),
    ],
)
def test_ranking_rejects_invalid_windows(
    tmp_path: Path,
    since: datetime,
    until: datetime,
    message: str,
) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)

    with pytest.raises(ValueError, match=message):
        RankingService(session_factory=session_factory).run(since=since, until=until)

    engine.dispose()


def test_default_scorer_implements_service_protocol() -> None:
    scorer = LexicalScorer()
    assert scorer.profile.profile_name == "thesis_ai_nlp_v1"
