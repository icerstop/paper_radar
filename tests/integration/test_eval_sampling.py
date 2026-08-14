"""Integration tests for the top-census-plus-SRS-remainder labeling sample."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from paper_radar.db.models import Paper
from paper_radar.db.session import create_engine, create_session_factory, upgrade_database
from paper_radar.domain.enums import PaperStatus, PublicationStatus
from paper_radar.evaluation.sampling import (
    DEFAULT_SAMPLE_SEED,
    REMAINDER_SRS_COMPONENT,
    SAMPLING_METHOD,
    TOP_CENSUS_COMPONENT,
    EvalSampleError,
    build_eval_sample,
    latest_ranking_run_id,
    write_eval_sample_csv,
    write_eval_sample_manifest,
)
from paper_radar.ranking.service import RankingService

WINDOW_START = datetime(2026, 8, 1, tzinfo=UTC)
WINDOW_END = datetime(2026, 8, 8, tzinfo=UTC)
PAPER_COUNT = 100
TOP_CENSUS_SIZE = 20
REMAINDER_SAMPLE_SIZE = 30
REMAINDER_POPULATION = PAPER_COUNT - TOP_CENSUS_SIZE  # 80


def _database_url(tmp_path: Path) -> str:
    return f"sqlite+pysqlite:///{(tmp_path / 'eval-sampling.sqlite').as_posix()}"


def _make_paper(index: int) -> Paper:
    title = f"Paper {index:03d}: A Study of Various Topics"
    published_at = WINDOW_START + timedelta(hours=index)
    return Paper(
        canonical_key=f"test:{index:03d}",
        title=title,
        normalized_title=title.casefold(),
        abstract="A short abstract for testing purposes.",
        categories=["cs.CL"],
        topics=[],
        published_at=published_at,
        updated_at=None,
        publication_status=PublicationStatus.PREPRINT,
        status=PaperStatus.NORMALIZED,
        created_at=published_at,
        last_seen_at=published_at,
    )


def _seed_ranked_papers(tmp_path: Path, *, count: int = PAPER_COUNT) -> tuple[str, str]:
    """Insert `count` papers and run a real ranking; return (database_url, ranking_run_id)."""

    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    session_factory = create_session_factory(engine)
    with session_factory.begin() as session:
        for index in range(count):
            session.add(_make_paper(index))

    result = RankingService(session_factory=session_factory).run(
        since=WINDOW_START, until=WINDOW_END + timedelta(days=1)
    )
    engine.dispose()
    return database_url, str(result.run_id)


def _build(run_id: str, database_url: str, *, seed: int = DEFAULT_SAMPLE_SEED):
    engine = create_engine(database_url)
    try:
        with create_session_factory(engine)() as session:
            return build_eval_sample(
                session,
                ranking_run_id=run_id,
                top_census_size=TOP_CENSUS_SIZE,
                remainder_sample_size=REMAINDER_SAMPLE_SIZE,
                seed=seed,
            )
    finally:
        engine.dispose()


def test_ranks_1_to_census_size_are_always_fully_included(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    result = _build(run_id, database_url)

    census_ranks = {
        paper.lexical_rank
        for paper in result.papers
        if paper.sample_component == TOP_CENSUS_COMPONENT
    }
    assert census_ranks == set(range(1, TOP_CENSUS_SIZE + 1))


def test_no_rank_in_the_remainder_has_zero_selection_probability(tmp_path: Path) -> None:
    """Every rank in 21..100 must be reachable by the SRS draw, unlike the old tercile design.

    With sample_size=30 drawn from a pool of 80, any individual rank's
    per-draw selection probability is 30/80 = 0.375, so the chance it is
    never selected across 20 independent seeds is 0.625**20 ~= 3e-5 --
    negligible flake risk. This specifically checks the two boundary ranks
    (the first and last remainder ranks), which are exactly the ranks the
    previous "literal top-N slice" design silently excluded.
    """

    database_url, run_id = _seed_ranked_papers(tmp_path)
    selected_ranks: set[int] = set()
    for seed in range(20):
        result = _build(run_id, database_url, seed=seed)
        selected_ranks.update(
            paper.lexical_rank
            for paper in result.papers
            if paper.sample_component == REMAINDER_SRS_COMPONENT
        )

    first_remainder_rank = TOP_CENSUS_SIZE + 1
    last_remainder_rank = PAPER_COUNT
    assert first_remainder_rank in selected_ranks
    assert last_remainder_rank in selected_ranks


def test_exact_total_sample_size(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    result = _build(run_id, database_url)

    assert len(result.papers) == TOP_CENSUS_SIZE + REMAINDER_SAMPLE_SIZE
    assert result.top_census_size == TOP_CENSUS_SIZE
    assert result.remainder_population_size == REMAINDER_POPULATION
    assert result.remainder_sample_size == REMAINDER_SAMPLE_SIZE
    assert result.population_size == PAPER_COUNT


def test_build_eval_sample_is_deterministic_for_the_same_seed(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)

    first = _build(run_id, database_url, seed=DEFAULT_SAMPLE_SEED)
    second = _build(run_id, database_url, seed=DEFAULT_SAMPLE_SEED)

    assert [paper.paper_id for paper in first.papers] == [paper.paper_id for paper in second.papers]
    assert [paper.sample_component for paper in first.papers] == [
        paper.sample_component for paper in second.papers
    ]


def test_different_seed_can_produce_a_different_remainder_sample(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)

    first = _build(run_id, database_url, seed=1)
    second = _build(run_id, database_url, seed=2)

    first_remainder_ids = {
        paper.paper_id
        for paper in first.papers
        if paper.sample_component == REMAINDER_SRS_COMPONENT
    }
    second_remainder_ids = {
        paper.paper_id
        for paper in second.papers
        if paper.sample_component == REMAINDER_SRS_COMPONENT
    }
    assert first_remainder_ids != second_remainder_ids


def test_no_duplicate_rows(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    result = _build(run_id, database_url)

    paper_ids = [paper.paper_id for paper in result.papers]
    assert len(paper_ids) == len(set(paper_ids))
    ranks = [paper.lexical_rank for paper in result.papers]
    assert len(ranks) == len(set(ranks))


def test_correct_inclusion_probabilities_and_sampling_weights(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    result = _build(run_id, database_url)

    expected_pi = REMAINDER_SAMPLE_SIZE / REMAINDER_POPULATION
    expected_weight = REMAINDER_POPULATION / REMAINDER_SAMPLE_SIZE
    assert result.remainder_inclusion_probability == pytest.approx(expected_pi)

    for paper in result.papers:
        if paper.sample_component == TOP_CENSUS_COMPONENT:
            assert paper.inclusion_probability == 1.0
            assert paper.sampling_weight == 1.0
        else:
            assert paper.inclusion_probability == pytest.approx(expected_pi)
            assert paper.sampling_weight == pytest.approx(expected_weight)


def test_build_eval_sample_errors_when_no_ranking_run_exists(tmp_path: Path) -> None:
    database_url = _database_url(tmp_path)
    upgrade_database(database_url)
    engine = create_engine(database_url)
    with (
        create_session_factory(engine)() as session,
        pytest.raises(EvalSampleError, match="no successful ranking run"),
    ):
        build_eval_sample(session)
    engine.dispose()


def test_build_eval_sample_rejects_non_positive_top_census_size(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    engine = create_engine(database_url)
    with (
        create_session_factory(engine)() as session,
        pytest.raises(EvalSampleError, match="top_census_size must be at least 1"),
    ):
        build_eval_sample(session, ranking_run_id=run_id, top_census_size=0)
    engine.dispose()


def test_latest_ranking_run_id_returns_the_most_recent_success(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    engine = create_engine(database_url)
    with create_session_factory(engine)() as session:
        assert latest_ranking_run_id(session) == run_id
    engine.dispose()


def test_write_eval_sample_csv_and_manifest_round_trip(tmp_path: Path) -> None:
    database_url, run_id = _seed_ranked_papers(tmp_path)
    result = _build(run_id, database_url)

    csv_path = tmp_path / "sample.csv"
    manifest_path = tmp_path / "sample.manifest.json"
    write_eval_sample_csv(result, csv_path)
    write_eval_sample_manifest(result, manifest_path)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(result.papers) == TOP_CENSUS_SIZE + REMAINDER_SAMPLE_SIZE
    first = rows[0]
    assert first["relevance_0_3"] == ""
    assert first["would_read"] == ""
    assert first["would_post"] == ""
    assert first["primary_topic"] == ""
    assert first["notes"] == ""
    assert first["ranking_run_id"] == run_id
    assert first["sample_seed"] == str(DEFAULT_SAMPLE_SEED)
    assert first["sample_component"] in {TOP_CENSUS_COMPONENT, REMAINDER_SRS_COMPONENT}
    census_row = next(row for row in rows if row["sample_component"] == TOP_CENSUS_COMPONENT)
    assert census_row["inclusion_probability"] == "1.0"
    assert census_row["sampling_weight"] == "1.0"
    remainder_row = next(row for row in rows if row["sample_component"] == REMAINDER_SRS_COMPONENT)
    assert float(remainder_row["inclusion_probability"]) == pytest.approx(
        REMAINDER_SAMPLE_SIZE / REMAINDER_POPULATION
    )
    assert float(remainder_row["sampling_weight"]) == pytest.approx(
        REMAINDER_POPULATION / REMAINDER_SAMPLE_SIZE
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in (
        "ranking_run_id",
        "profile_id",
        "profile_version",
        "algorithm_version",
        "config_hash",
        "population_size",
        "top_census_size",
        "remainder_population_size",
        "remainder_sample_size",
        "sampling_method",
        "seed",
        "remainder_inclusion_probability",
        "created_at",
    ):
        assert key in manifest, f"manifest is missing required field {key!r}"
    assert manifest["ranking_run_id"] == run_id
    assert manifest["sampling_method"] == SAMPLING_METHOD
    assert manifest["seed"] == DEFAULT_SAMPLE_SEED
    assert manifest["population_size"] == PAPER_COUNT
    assert manifest["top_census_size"] == TOP_CENSUS_SIZE
    assert manifest["remainder_population_size"] == REMAINDER_POPULATION
    assert manifest["remainder_sample_size"] == REMAINDER_SAMPLE_SIZE
    assert manifest["remainder_inclusion_probability"] == pytest.approx(
        REMAINDER_SAMPLE_SIZE / REMAINDER_POPULATION
    )
