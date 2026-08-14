import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from typer.testing import CliRunner

from paper_radar.cli import _load_ranked_papers, _resolve_interval, app
from paper_radar.config import Settings
from paper_radar.db.models import Paper
from paper_radar.db.repositories import PaperRepository
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.models import PaperRecord
from paper_radar.ranking import LexicalScorer, load_topic_profile
from paper_radar.ranking.service import RankingService


def test_cli_help_has_no_database_or_network_side_effects() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "db" in result.output
    assert "rank" in result.output
    assert "list" in result.output


def test_ingest_help_is_available() -> None:
    result = CliRunner().invoke(app, ["ingest", "--help"])
    output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.output)

    assert result.exit_code == 0
    assert "--window" in output
    assert "--since" in output
    assert "--until" in output


def test_window_interval_is_utc_and_half_open() -> None:
    now = datetime(2026, 8, 14, 12, tzinfo=UTC)

    since, until = _resolve_interval(
        window="7d",
        since=None,
        until=None,
        default_window_days=3,
        now=now,
    )

    assert since == datetime(2026, 8, 7, 12, tzinfo=UTC)
    assert until == now


def test_rank_and_list_commands_render_persisted_explanations(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'cli.sqlite').as_posix()}"
    upgrade_database(database_url)
    engine = create_engine(database_url)
    with create_session_factory(engine).begin() as session:
        PaperRepository(session).upsert(
            PaperRecord(
                title="Authorship Verification with Style Embeddings",
                abstract="We study robust writer verification across domains.",
                authors=["Ada Example"],
                published_at=datetime(2026, 8, 10, tzinfo=UTC),
                arxiv_id="2608.12345",
                arxiv_version=1,
                source_name="arxiv",
                source_record_id="2608.12345v1",
                categories=["cs.CL"],
            ),
            seen_at=datetime(2026, 8, 11, tzinfo=UTC),
        )
    engine.dispose()

    runner = CliRunner()
    environment = {"DATABASE_URL": database_url, "LOG_LEVEL": "WARNING"}
    seven_day_interval = [
        "--since",
        "2026-08-08",
        "--until",
        "2026-08-15",
        "--limit",
        "5",
    ]
    one_day_interval = [
        "--since",
        "2026-08-14",
        "--until",
        "2026-08-15",
        "--limit",
        "5",
    ]

    ranked = runner.invoke(app, ["rank", *seven_day_interval], env=environment)
    short_ranked = runner.invoke(app, ["rank", *one_day_interval], env=environment)

    engine = create_engine(database_url)
    with create_session_factory(engine).begin() as session:
        paper = session.scalar(select(Paper))
        assert paper is not None
        paper.title = "Mutable canonical title"
        paper.published_at = datetime(2020, 1, 1, tzinfo=UTC)
        paper.updated_at = None
    engine.dispose()

    listed = runner.invoke(app, ["list", *seven_day_interval], env=environment)

    assert ranked.exit_code == 0, ranked.output
    assert "Authorship Verification with Style Embeddings" in ranked.output
    assert "thesis relevance (lexical)" in ranked.output
    assert "+ authorship verification in title" in ranked.output
    assert short_ranked.exit_code == 0, short_ranked.output
    assert "0 paper(s) shown" in short_ranked.output
    assert listed.exit_code == 0, listed.output
    assert "Authorship Verification with Style Embeddings" in listed.output
    assert "Mutable canonical title" not in listed.output
    assert "+ authorship verification in title" in listed.output


def test_list_requires_the_exact_profile_content_hash(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'profile-hash.sqlite').as_posix()}"
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    with session_factory.begin() as session:
        PaperRepository(session).upsert(
            PaperRecord(
                title="Stylometry for Authorship Verification",
                authors=["Ada Example"],
                published_at=datetime(2026, 8, 10, tzinfo=UTC),
                arxiv_id="2608.54321",
                arxiv_version=1,
                source_name="arxiv",
                source_record_id="2608.54321v1",
                categories=["cs.CL"],
            ),
            seen_at=datetime(2026, 8, 11, tzinfo=UTC),
        )

    profile = load_topic_profile()
    since = datetime(2026, 8, 8, tzinfo=UTC)
    until = datetime(2026, 8, 15, tzinfo=UTC)
    RankingService(
        session_factory=session_factory,
        scorer=LexicalScorer(profile),
    ).run(since=since, until=until)
    engine.dispose()

    settings = Settings(_env_file=None, database_url=database_url)
    unchanged = _load_ranked_papers(
        settings=settings,
        profile=profile,
        since=since,
        until=until,
        limit=5,
    )
    changed_without_version_bump = profile.model_copy(
        update={"description": f"{profile.description} Changed content."}
    )
    changed = _load_ranked_papers(
        settings=settings,
        profile=changed_without_version_bump,
        since=since,
        until=until,
        limit=5,
    )

    assert unchanged is not None
    assert changed is None


def test_relative_list_window_accepts_only_a_recent_run_of_the_same_duration(
    tmp_path: Path,
) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'relative-window.sqlite').as_posix()}"
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    with session_factory.begin() as session:
        PaperRepository(session).upsert(
            PaperRecord(
                title="Authorship Verification Across Domains",
                authors=["Ada Example"],
                published_at=datetime(2026, 8, 10, tzinfo=UTC),
                arxiv_id="2608.98765",
                arxiv_version=1,
                source_name="arxiv",
                source_record_id="2608.98765v1",
                categories=["cs.CL"],
            ),
            seen_at=datetime(2026, 8, 11, tzinfo=UTC),
        )

    profile = load_topic_profile()
    ranked_since = datetime(2026, 8, 8, 12, tzinfo=UTC)
    ranked_until = datetime(2026, 8, 15, 12, tzinfo=UTC)
    RankingService(
        session_factory=session_factory,
        scorer=LexicalScorer(profile),
    ).run(since=ranked_since, until=ranked_until)
    engine.dispose()

    settings = Settings(_env_file=None, database_url=database_url)
    query_since = ranked_since + timedelta(seconds=10)
    query_until = ranked_until + timedelta(seconds=10)

    assert (
        _load_ranked_papers(
            settings=settings,
            profile=profile,
            since=query_since,
            until=query_until,
            limit=5,
        )
        is None
    )
    compatible = _load_ranked_papers(
        settings=settings,
        profile=profile,
        since=query_since,
        until=query_until,
        limit=5,
        allow_compatible_window=True,
    )

    assert compatible is not None
    assert len(compatible[1]) == 1

    stale_since = ranked_since + timedelta(minutes=6)
    stale_until = ranked_until + timedelta(minutes=6)
    assert (
        _load_ranked_papers(
            settings=settings,
            profile=profile,
            since=stale_since,
            until=stale_until,
            limit=5,
            allow_compatible_window=True,
        )
        is None
    )
