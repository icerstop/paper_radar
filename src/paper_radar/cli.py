"""Paper Radar command-line interface."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from typing import Annotated

import typer
from sqlalchemy import select

from paper_radar.config import Settings
from paper_radar.db.migrations import upgrade_database
from paper_radar.db.models import Paper, PaperScore, RankingRun
from paper_radar.db.session import create_engine, create_session_factory
from paper_radar.domain.enums import RunStatus
from paper_radar.domain.models import IngestionRunResult
from paper_radar.domain.scoring import ScoreReason, TopicProfile
from paper_radar.ingestion.service import IngestionService
from paper_radar.logging import configure_logging
from paper_radar.ranking import LexicalScorer, load_topic_profile, load_topic_profile_path
from paper_radar.ranking.lexical import LEXICAL_ALGORITHM_VERSION
from paper_radar.ranking.service import (
    RankedPaper,
    RankingRunResult,
    RankingService,
    ranking_config_hash,
)
from paper_radar.sources import (
    ArxivSource,
    OpenAlexSource,
    PaperEnricher,
    PaperSource,
    SemanticScholarEnricher,
)

app = typer.Typer(
    name="paper-radar",
    help="Discover, reconcile, and rank recent research-paper metadata.",
    no_args_is_help=True,
)
db_app = typer.Typer(help="Manage the local metadata database.", no_args_is_help=True)
app.add_typer(db_app, name="db")

_DURATION_RE = re.compile(r"^(?P<amount>[1-9]\d*)(?P<unit>[smhdw])$")
_DURATION_UNITS = {
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}
_MAX_COMPATIBLE_WINDOW_SKEW = timedelta(minutes=5)


def _parse_duration(value: str) -> timedelta:
    match = _DURATION_RE.fullmatch(value.strip().casefold())
    if match is None:
        raise typer.BadParameter("window must look like 12h, 7d, or 2w")
    amount = int(match.group("amount"))
    unit = _DURATION_UNITS[match.group("unit")]
    return timedelta(**{unit: amount})


def _parse_datetime(value: str, *, option_name: str) -> datetime:
    normalized = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise typer.BadParameter(
            f"{option_name} must be an ISO date or datetime",
            param_hint=f"--{option_name}",
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _resolve_interval(
    *,
    window: str | None,
    since: str | None,
    until: str | None,
    default_window_days: int,
    now: datetime | None = None,
) -> tuple[datetime, datetime]:
    if window is not None and (since is not None or until is not None):
        raise typer.BadParameter("--window cannot be combined with --since or --until")
    if (since is None) != (until is None):
        raise typer.BadParameter("--since and --until must be supplied together")

    if since is not None and until is not None:
        since_at = _parse_datetime(since, option_name="since")
        until_at = _parse_datetime(until, option_name="until")
    else:
        until_at = (now or datetime.now(UTC)).astimezone(UTC)
        duration = _parse_duration(window or f"{default_window_days}d")
        since_at = until_at - duration

    if since_at >= until_at:
        raise typer.BadParameter("the interval must have since earlier than until")
    return since_at, until_at


def _configured_profile(settings: Settings) -> TopicProfile:
    if settings.topic_profile_path is not None:
        return load_topic_profile_path(settings.topic_profile_path)
    return load_topic_profile()


def _openalex_search_terms(profile: TopicProfile) -> tuple[str, ...]:
    """Use representative high-priority phrases for bounded discovery."""

    return tuple(dict.fromkeys(rule.phrases[0] for rule in profile.strong_topics))


async def _run_ingestion(
    *,
    settings: Settings,
    profile: TopicProfile,
    since: datetime,
    until: datetime,
) -> IngestionRunResult:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        async with AsyncExitStack() as stack:
            sources: list[PaperSource] = []
            enrichers: list[PaperEnricher] = []
            if settings.arxiv_enabled:
                arxiv = await stack.enter_async_context(
                    ArxivSource(
                        base_url=str(settings.arxiv_base_url),
                        categories=settings.arxiv_categories,
                        page_size=settings.arxiv_page_size,
                        request_delay_seconds=settings.arxiv_request_delay_seconds,
                        timeout_seconds=settings.arxiv_timeout_seconds,
                        max_retries=settings.arxiv_max_retries,
                        max_retry_after_seconds=settings.arxiv_max_retry_after_seconds,
                        user_agent=settings.arxiv_user_agent,
                    )
                )
                sources.append(arxiv)
            if settings.openalex_enabled:
                openalex_key = (
                    settings.openalex_api_key.get_secret_value()
                    if settings.openalex_api_key is not None
                    else None
                )
                openalex = await stack.enter_async_context(
                    OpenAlexSource(
                        search_terms=_openalex_search_terms(profile),
                        base_url=str(settings.openalex_base_url),
                        api_key=openalex_key,
                        page_size=settings.openalex_page_size,
                        request_delay_seconds=settings.openalex_request_delay_seconds,
                        timeout_seconds=settings.openalex_timeout_seconds,
                        max_retries=settings.openalex_max_retries,
                        max_retry_after_seconds=settings.openalex_max_retry_after_seconds,
                        max_pages_per_query=settings.openalex_max_pages_per_query,
                        user_agent=settings.arxiv_user_agent,
                    )
                )
                sources.append(openalex)
                enrichers.append(openalex)
            if settings.semantic_scholar_enabled:
                semantic_key = (
                    settings.semantic_scholar_api_key.get_secret_value()
                    if settings.semantic_scholar_api_key is not None
                    else None
                )
                semantic_scholar = await stack.enter_async_context(
                    SemanticScholarEnricher(
                        base_url=str(settings.semantic_scholar_base_url),
                        api_key=semantic_key,
                        batch_size=settings.semantic_scholar_batch_size,
                        request_delay_seconds=settings.semantic_scholar_request_delay_seconds,
                        timeout_seconds=settings.semantic_scholar_timeout_seconds,
                        max_retries=settings.semantic_scholar_max_retries,
                        max_retry_after_seconds=settings.semantic_scholar_max_retry_after_seconds,
                        user_agent=settings.arxiv_user_agent,
                    )
                )
                enrichers.append(semantic_scholar)

            service = IngestionService(
                sources=sources,
                enrichers=enrichers,
                session_factory=session_factory,
            )
            return await service.run(since=since, until=until)
    finally:
        engine.dispose()


def _run_ranking(
    *,
    settings: Settings,
    profile: TopicProfile,
    since: datetime,
    until: datetime,
) -> RankingRunResult:
    engine = create_engine(settings.database_url)
    try:
        service = RankingService(
            session_factory=create_session_factory(engine),
            scorer=LexicalScorer(profile),
        )
        return service.run(since=since, until=until)
    finally:
        engine.dispose()


def _load_ranked_papers(
    *,
    settings: Settings,
    profile: TopicProfile,
    since: datetime,
    until: datetime,
    limit: int,
    allow_compatible_window: bool = False,
) -> tuple[str, tuple[RankedPaper, ...]] | None:
    """Load membership from one matching immutable ranking run.

    Explicit intervals require exact persisted boundaries. Relative-window CLI
    requests may reuse a run of the same duration whose end is at most five
    minutes older. This tolerates the small clock shift between sequential
    ``rank --window`` and ``list --window`` commands without silently serving a
    stale or differently sized ranking.
    """

    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            config_hash = ranking_config_hash(
                profile,
                algorithm_version=LEXICAL_ALGORITHM_VERSION,
            )
            candidates = list(
                session.scalars(
                    select(RankingRun)
                    .where(
                        RankingRun.status == "SUCCESS",
                        RankingRun.profile_name == profile.profile_name,
                        RankingRun.profile_version == profile.profile_version,
                        RankingRun.algorithm_version == LEXICAL_ALGORITHM_VERSION,
                        RankingRun.config_hash == config_hash,
                    )
                    .order_by(RankingRun.started_at.desc(), RankingRun.id.desc())
                )
            )
            run = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate.window_start == since and candidate.window_end == until
                ),
                None,
            )
            if run is None and allow_compatible_window:
                requested_duration = until - since
                run = next(
                    (
                        candidate
                        for candidate in candidates
                        if candidate.window_end - candidate.window_start == requested_duration
                        and timedelta(0)
                        <= until - candidate.window_end
                        <= _MAX_COMPATIBLE_WINDOW_SKEW
                    ),
                    None,
                )
            if run is None:
                return None
            rows = session.execute(
                select(PaperScore, Paper)
                .join(Paper, PaperScore.paper_id == Paper.id)
                .where(
                    PaperScore.ranking_run_id == run.id,
                    PaperScore.score_type == "thesis_relevance_lexical",
                )
            ).all()
            ranked: list[RankedPaper] = []
            for score, paper in rows:
                raw_recency = score.features.get("recency_at")
                if isinstance(raw_recency, str):
                    recency = _parse_datetime(raw_recency, option_name="persisted recency_at")
                else:
                    timestamps = tuple(
                        value
                        for value in (paper.published_at, paper.updated_at)
                        if value is not None
                    )
                    recency = max(timestamps) if timestamps else paper.last_seen_at
                reasons = tuple(ScoreReason.model_validate(item) for item in score.reasons)
                raw_score = score.features.get("raw_score", int(score.score_value))
                positive_total = score.features.get("positive_total", 0)
                negative_total = score.features.get("negative_total", 0)
                persisted_key = score.features.get("canonical_key")
                persisted_title = score.features.get("title")
                ranked.append(
                    RankedPaper(
                        paper_id=paper.id,
                        canonical_key=(
                            persisted_key
                            if isinstance(persisted_key, str) and persisted_key
                            else paper.canonical_key
                        ),
                        title=(
                            persisted_title
                            if isinstance(persisted_title, str) and persisted_title
                            else paper.title
                        ),
                        recency_at=recency,
                        score=int(score.score_value),
                        raw_score=int(raw_score),
                        positive_total=int(positive_total),
                        negative_total=int(negative_total),
                        input_hash=score.input_hash,
                        reasons=reasons,
                    )
                )
            ranked.sort(key=lambda item: (-item.score, -item.recency_at.timestamp(), item.paper_id))
            return run.id, tuple(ranked[:limit])
    finally:
        engine.dispose()


def _render_ranked_papers(
    papers: Sequence[RankedPaper],
    *,
    run_id: str,
    limit: int,
) -> None:
    typer.echo(f"Ranking run {run_id}: {len(papers)} paper(s) shown")
    for position, paper in enumerate(papers[:limit], start=1):
        typer.echo(f"{position}. {paper.title}")
        typer.echo(f"   thesis relevance (lexical): {paper.score}")
        typer.echo(f"   canonical key: {paper.canonical_key}")
        typer.echo("   reasons:")
        if not paper.reasons:
            typer.echo("   = no configured lexical feature matched")
        for reason in paper.reasons:
            sign = "+" if reason.contribution > 0 else "-"
            typer.echo(
                f"   {sign} {reason.value} in {reason.location.value} ({reason.contribution:+d})"
            )


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Upgrade the configured database to the latest Alembic revision."""

    settings = Settings()
    configure_logging(settings.log_level)
    upgrade_database(settings.database_url)
    typer.echo("Database upgraded to head.")


@app.command()
def ingest(
    window: Annotated[
        str | None,
        typer.Option(help="Relative UTC window such as 12h, 7d, or 2w."),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option(help="Inclusive ISO UTC date/datetime boundary."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option(help="Exclusive ISO UTC date/datetime boundary."),
    ] = None,
) -> None:
    """Discover and reconcile metadata from all enabled providers."""

    settings = Settings()
    configure_logging(settings.log_level)
    since_at, until_at = _resolve_interval(
        window=window,
        since=since,
        until=until,
        default_window_days=settings.ingestion_window_days,
    )
    result = asyncio.run(
        _run_ingestion(
            settings=settings,
            profile=_configured_profile(settings),
            since=since_at,
            until=until_at,
        )
    )
    typer.echo(result.model_dump_json(indent=2))
    if result.status is not RunStatus.SUCCESS:
        raise typer.Exit(code=1)


@app.command()
def rank(
    window: Annotated[
        str | None,
        typer.Option(help="Relative UTC window such as 12h, 7d, or 2w."),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option(help="Inclusive ISO UTC date/datetime boundary."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option(help="Exclusive ISO UTC date/datetime boundary."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum number of ranked papers to print."),
    ] = None,
) -> None:
    """Compute and persist an explainable deterministic lexical ranking."""

    settings = Settings()
    configure_logging(settings.log_level)
    since_at, until_at = _resolve_interval(
        window=window,
        since=since,
        until=until,
        default_window_days=settings.ingestion_window_days,
    )
    result = _run_ranking(
        settings=settings,
        profile=_configured_profile(settings),
        since=since_at,
        until=until_at,
    )
    _render_ranked_papers(
        result.ranked_papers,
        run_id=str(result.run_id),
        limit=limit or settings.ranking_default_limit,
    )


@app.command("list")
def list_papers(
    window: Annotated[
        str | None,
        typer.Option(help="Relative UTC window such as 12h, 7d, or 2w."),
    ] = None,
    since: Annotated[
        str | None,
        typer.Option(help="Inclusive ISO UTC date/datetime boundary."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option(help="Exclusive ISO UTC date/datetime boundary."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Maximum number of ranked papers to print."),
    ] = None,
) -> None:
    """Show recent papers from the latest successful ranking run."""

    settings = Settings()
    configure_logging(settings.log_level)
    relative_window_requested = since is None and until is None
    since_at, until_at = _resolve_interval(
        window=window,
        since=since,
        until=until,
        default_window_days=settings.ingestion_window_days,
    )
    selected_limit = limit or settings.ranking_default_limit
    result = _load_ranked_papers(
        settings=settings,
        profile=_configured_profile(settings),
        since=since_at,
        until=until_at,
        limit=selected_limit,
        allow_compatible_window=relative_window_requested,
    )
    if result is None:
        typer.echo(
            "No successful ranking run matches the configured profile and requested window.",
            err=True,
        )
        raise typer.Exit(code=1)
    run_id, papers = result
    _render_ranked_papers(papers, run_id=run_id, limit=selected_limit)


if __name__ == "__main__":  # pragma: no cover - console entry point covers this path.
    app()
