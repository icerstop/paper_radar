import csv
import json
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


def _seed_papers_for_eval(session_factory, count: int) -> None:
    with session_factory.begin() as session:
        for index in range(count):
            PaperRepository(session).upsert(
                PaperRecord(
                    title=f"Paper Number {index:03d}: A Study of Various Topics",
                    abstract="A short abstract for evaluation-workflow testing.",
                    authors=["Ada Example"],
                    published_at=datetime(2026, 8, 10, tzinfo=UTC),
                    arxiv_id=f"2608.{20000 + index:05d}",
                    arxiv_version=1,
                    source_name="arxiv",
                    source_record_id=f"2608.{20000 + index:05d}v1",
                    categories=["cs.CL"],
                ),
                seen_at=datetime(2026, 8, 11, tzinfo=UTC),
            )


def test_eval_export_sample_and_score_round_trip(tmp_path: Path) -> None:
    # A top-40 census is mandatory for `eval score`'s fixed Precision@40
    # cutoff, so the seeded corpus must be at least census + remainder.
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'eval-cli.sqlite').as_posix()}"
    upgrade_database(database_url)
    engine = create_engine(database_url)
    _seed_papers_for_eval(create_session_factory(engine), count=60)
    engine.dispose()

    runner = CliRunner()
    environment = {"DATABASE_URL": database_url, "LOG_LEVEL": "WARNING"}
    rank_result = runner.invoke(
        app, ["rank", "--since", "2026-08-08", "--until", "2026-08-15"], env=environment
    )
    assert rank_result.exit_code == 0, rank_result.output

    output_csv = tmp_path / "sample.csv"
    export_result = runner.invoke(
        app,
        [
            "eval",
            "export-sample",
            "--top-census-size",
            "40",
            "--remainder-size",
            "10",
            "--output",
            str(output_csv),
        ],
        env=environment,
    )
    assert export_result.exit_code == 0, export_result.output
    assert "Wrote 50 paper(s)" in export_result.output
    assert "Top census: ranks 1..40" in export_result.output
    assert output_csv.exists()
    manifest_path = output_csv.with_suffix(".manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["top_census_size"] == 40
    assert manifest["remainder_sample_size"] == 10
    assert manifest["remainder_population_size"] == 20
    assert manifest["sampling_method"] == "top_census_plus_srs_remainder"

    # Re-running without --force must not clobber an in-progress labeling file.
    repeat_result = runner.invoke(
        app,
        ["eval", "export-sample", "--output", str(output_csv)],
        env=environment,
    )
    assert repeat_result.exit_code == 1
    assert "already exists" in repeat_result.output

    with output_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 50
    remainder_relevant_assigned = 0
    for row in rows:
        if row["sample_component"] == "top_census":
            row["relevance_0_3"] = "3" if int(row["lexical_rank"]) <= 5 else "0"
        else:
            # Mark exactly two remainder rows as must-read.
            if remainder_relevant_assigned < 2:
                row["relevance_0_3"] = "3"
                remainder_relevant_assigned += 1
            else:
                row["relevance_0_3"] = "0"

    labeled_csv = tmp_path / "labeled.csv"
    with labeled_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    score_result = runner.invoke(app, ["eval", "score", str(labeled_csv)], env=environment)

    assert score_result.exit_code == 0, score_result.output
    assert "Labeled papers: 50 (top_census=40, remainder_srs=10)" in score_result.output
    assert "Precision@10: 0.500 (5/10 relevance==3)" in score_result.output
    assert "Precision@20: 0.250 (5/20 relevance==3)" in score_result.output
    assert "Precision@40: 0.125 (5/40 relevance==3)" in score_result.output
    # R_hat_total = 5 (census) + weight(2.0) * 2 (remainder) = 9; R_topK = 5.
    assert "estimated_corpus_recall_at_10: 0.556" in score_result.output
    assert "estimated_corpus_recall_at_20: 0.556" in score_result.output
    assert "APPROXIMATE" in score_result.output
    assert "judged_pool_ndcg@10" in score_result.output
    assert "judged_pool_ndcg@20" in score_result.output
    assert "NOT corpus-level NDCG" in score_result.output


def test_eval_export_sample_fails_clearly_without_a_ranking_run(tmp_path: Path) -> None:
    database_url = f"sqlite+pysqlite:///{(tmp_path / 'eval-empty.sqlite').as_posix()}"
    upgrade_database(database_url)

    runner = CliRunner()
    environment = {"DATABASE_URL": database_url, "LOG_LEVEL": "WARNING"}
    result = runner.invoke(
        app,
        ["eval", "export-sample", "--output", str(tmp_path / "sample.csv")],
        env=environment,
    )

    assert result.exit_code == 1
    assert "no successful ranking run exists" in result.output


def test_eval_score_reports_incomplete_labeling(tmp_path: Path) -> None:
    csv_path = tmp_path / "partial.csv"
    fieldnames = [
        "paper_id",
        "lexical_rank",
        "relevance_0_3",
        "sample_component",
        "sampling_weight",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank in range(1, 6):
            writer.writerow(
                {
                    "paper_id": rank,
                    "lexical_rank": rank,
                    "relevance_0_3": "1",
                    "sample_component": "top_census",
                    "sampling_weight": "1.0",
                }
            )

    result = CliRunner().invoke(app, ["eval", "score", str(csv_path)])

    assert result.exit_code == 1
    assert "only 5 top_census row" in result.output
