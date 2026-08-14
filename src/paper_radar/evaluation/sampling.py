"""Deterministic top-census + SRS-remainder sampling for manual labeling.

Sampling design ("top_census_plus_srs_remainder"):

* Ranks ``1..top_census_size`` are a deterministic **census**: every paper is
  included, with inclusion probability 1. This is what makes Precision@K
  exact for any K <= top_census_size.
* Ranks ``top_census_size+1 .. N`` (the "remainder") are sampled with a
  reproducible **simple random sample without replacement**, drawn with
  ``random.Random(seed)``. Every remainder paper has the same, known, nonzero
  inclusion probability ``pi = n / M`` (``M`` = remainder population size,
  ``n`` = remainder sample size), which is what makes a Horvitz-Thompson
  estimate of total corpus relevance valid.

The previous "high/medium/low tercile" design is retired: it sampled the top
tercile as a literal top-N slice rather than as a census or a probability
sample of the whole tercile, which left ranks just below the slice with a
silently *zero* inclusion probability -- incompatible with any unbiased
recall estimator. See `docs/` conversation history for the analysis.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from paper_radar.db.models import Paper, PaperScore, RankingRun
from paper_radar.domain.models import utc_now

#: Bumped whenever the sampling algorithm or CSV/manifest shape changes, so a
#: previously exported sample remains distinguishable from a newer one.
EVAL_SAMPLE_VERSION = "eval_sample_v2"
SAMPLING_METHOD = "top_census_plus_srs_remainder"

#: Product defaults: a 40-paper certainty census plus an 80-paper SRS
#: remainder sample, for a 120-paper labeling batch.
DEFAULT_TOP_CENSUS_SIZE = 40
DEFAULT_REMAINDER_SAMPLE_SIZE = 80
DEFAULT_SAMPLE_SEED = 20260101

_SCORE_TYPE = "thesis_relevance_lexical"

TOP_CENSUS_COMPONENT = "top_census"
REMAINDER_SRS_COMPONENT = "remainder_srs"

CSV_FIELDNAMES: tuple[str, ...] = (
    "paper_id",
    "canonical_key",
    "title",
    "abstract",
    "lexical_score",
    "lexical_rank",
    "relevance_0_3",
    "would_read",
    "would_post",
    "primary_topic",
    "notes",
    "sample_component",
    "inclusion_probability",
    "sampling_weight",
    "ranking_run_id",
    "sample_seed",
)


class EvalSampleError(RuntimeError):
    """The requested ranking run cannot be sampled for manual labeling."""


@dataclass(frozen=True, slots=True)
class _RankedRow:
    """One scored paper from a ranking run, ordered exactly as the CLI shows it."""

    paper_id: int
    canonical_key: str
    title: str
    abstract: str | None
    score: int
    recency_at: datetime


@dataclass(frozen=True, slots=True)
class SampledPaper:
    """One paper selected into the labeling sample."""

    paper_id: int
    canonical_key: str
    title: str
    abstract: str | None
    lexical_score: int
    lexical_rank: int
    sample_component: str
    inclusion_probability: float
    sampling_weight: float


@dataclass(frozen=True, slots=True)
class EvalSampleResult:
    """A complete, reproducible labeling-sample draw."""

    ranking_run_id: str
    profile_name: str
    profile_version: str
    profile_id: str
    algorithm_version: str
    config_hash: str
    window_start: datetime
    window_end: datetime
    sample_seed: int
    sample_version: str
    sampling_method: str
    population_size: int
    top_census_size: int
    remainder_population_size: int
    remainder_sample_size: int
    remainder_inclusion_probability: float
    generated_at: datetime
    papers: tuple[SampledPaper, ...]


def latest_ranking_run_id(session: Session) -> str | None:
    """Return the most recently started successful ranking run, if any."""

    return session.scalar(
        select(RankingRun.id)
        .where(RankingRun.status == "SUCCESS")
        .order_by(RankingRun.started_at.desc(), RankingRun.id.desc())
        .limit(1)
    )


def _ranked_rows(session: Session, ranking_run_id: str) -> list[_RankedRow]:
    """Return every scored paper for a run, ordered exactly like `paper-radar list`."""

    rows = session.execute(
        select(PaperScore, Paper)
        .join(Paper, PaperScore.paper_id == Paper.id)
        .where(
            PaperScore.ranking_run_id == ranking_run_id,
            PaperScore.score_type == _SCORE_TYPE,
        )
    ).all()

    ranked: list[_RankedRow] = []
    for score, paper in rows:
        raw_recency = score.features.get("recency_at")
        if isinstance(raw_recency, str):
            recency_at = datetime.fromisoformat(raw_recency)
        else:
            timestamps = [
                value for value in (paper.published_at, paper.updated_at) if value is not None
            ]
            recency_at = max(timestamps) if timestamps else paper.last_seen_at
        ranked.append(
            _RankedRow(
                paper_id=paper.id,
                canonical_key=paper.canonical_key,
                title=paper.title,
                abstract=paper.abstract,
                score=int(score.score_value),
                recency_at=recency_at,
            )
        )

    ranked.sort(key=lambda item: (-item.score, -item.recency_at.timestamp(), item.paper_id))
    return ranked


def build_eval_sample(
    session: Session,
    *,
    ranking_run_id: str | None = None,
    top_census_size: int = DEFAULT_TOP_CENSUS_SIZE,
    remainder_sample_size: int = DEFAULT_REMAINDER_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> EvalSampleResult:
    """Build one deterministic top-census-plus-SRS-remainder labeling sample.

    Reproducibility: the ranked ordering is a pure database read (no
    rescoring), and the remainder draw is `random.Random(seed).sample(...)`
    over that fixed, deterministic ordering, so the same
    `(ranking_run_id, top_census_size, remainder_sample_size, seed)` over an
    unchanged database always yields the same rows.
    """

    if top_census_size < 1:
        raise EvalSampleError(f"top_census_size must be at least 1, got {top_census_size}")
    if remainder_sample_size < 0:
        raise EvalSampleError(
            f"remainder_sample_size must not be negative, got {remainder_sample_size}"
        )

    resolved_run_id = ranking_run_id or latest_ranking_run_id(session)
    if resolved_run_id is None:
        raise EvalSampleError("no successful ranking run exists; run `paper-radar rank` first")
    run = session.get(RankingRun, resolved_run_id)
    if run is None:
        raise EvalSampleError(f"unknown ranking run: {resolved_run_id!r}")
    if run.status != "SUCCESS":
        raise EvalSampleError(
            f"ranking run {resolved_run_id!r} is not successful (status={run.status!r})"
        )

    ranked = _ranked_rows(session, resolved_run_id)
    if not ranked:
        raise EvalSampleError(f"ranking run {resolved_run_id!r} scored zero papers")

    population_size = len(ranked)
    census_size = min(top_census_size, population_size)
    census_rows = ranked[:census_size]
    remainder_rows = ranked[census_size:]
    remainder_population = len(remainder_rows)
    sample_size = min(remainder_sample_size, remainder_population)

    rng = random.Random(seed)
    remainder_selected = rng.sample(remainder_rows, sample_size) if sample_size > 0 else []

    inclusion_probability = sample_size / remainder_population if remainder_population > 0 else 0.0
    sampling_weight = remainder_population / sample_size if sample_size > 0 else 0.0

    rank_by_paper_id = {row.paper_id: index + 1 for index, row in enumerate(ranked)}

    papers: list[SampledPaper] = []
    for row in census_rows:
        papers.append(
            SampledPaper(
                paper_id=row.paper_id,
                canonical_key=row.canonical_key,
                title=row.title,
                abstract=row.abstract,
                lexical_score=row.score,
                lexical_rank=rank_by_paper_id[row.paper_id],
                sample_component=TOP_CENSUS_COMPONENT,
                inclusion_probability=1.0,
                sampling_weight=1.0,
            )
        )
    for row in remainder_selected:
        papers.append(
            SampledPaper(
                paper_id=row.paper_id,
                canonical_key=row.canonical_key,
                title=row.title,
                abstract=row.abstract,
                lexical_score=row.score,
                lexical_rank=rank_by_paper_id[row.paper_id],
                sample_component=REMAINDER_SRS_COMPONENT,
                inclusion_probability=inclusion_probability,
                sampling_weight=sampling_weight,
            )
        )
    papers.sort(key=lambda paper: paper.lexical_rank)

    return EvalSampleResult(
        ranking_run_id=resolved_run_id,
        profile_name=run.profile_name,
        profile_version=run.profile_version,
        profile_id=f"{run.profile_name}:{run.profile_version}",
        algorithm_version=run.algorithm_version,
        config_hash=run.config_hash,
        window_start=run.window_start,
        window_end=run.window_end,
        sample_seed=seed,
        sample_version=EVAL_SAMPLE_VERSION,
        sampling_method=SAMPLING_METHOD,
        population_size=population_size,
        top_census_size=census_size,
        remainder_population_size=remainder_population,
        remainder_sample_size=sample_size,
        remainder_inclusion_probability=inclusion_probability,
        generated_at=utc_now(),
        papers=tuple(papers),
    )


def write_eval_sample_csv(result: EvalSampleResult, path: Path) -> None:
    """Write the labeling CSV with every human-label column left blank."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for paper in result.papers:
            writer.writerow(
                {
                    "paper_id": paper.paper_id,
                    "canonical_key": paper.canonical_key,
                    "title": paper.title,
                    "abstract": paper.abstract or "",
                    "lexical_score": paper.lexical_score,
                    "lexical_rank": paper.lexical_rank,
                    "relevance_0_3": "",
                    "would_read": "",
                    "would_post": "",
                    "primary_topic": "",
                    "notes": "",
                    "sample_component": paper.sample_component,
                    "inclusion_probability": round(paper.inclusion_probability, 8),
                    "sampling_weight": round(paper.sampling_weight, 8),
                    "ranking_run_id": result.ranking_run_id,
                    "sample_seed": result.sample_seed,
                }
            )


def write_eval_sample_manifest(result: EvalSampleResult, path: Path) -> None:
    """Write a durable JSON audit record alongside the CSV.

    Field names match the agreed evaluation-protocol contract exactly
    (``seed``, ``created_at``, ``population_size``, ...) so the manifest can
    be consumed without translation.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ranking_run_id": result.ranking_run_id,
        "profile_id": result.profile_id,
        "profile_name": result.profile_name,
        "profile_version": result.profile_version,
        "algorithm_version": result.algorithm_version,
        "config_hash": result.config_hash,
        "population_size": result.population_size,
        "top_census_size": result.top_census_size,
        "remainder_population_size": result.remainder_population_size,
        "remainder_sample_size": result.remainder_sample_size,
        "sampling_method": result.sampling_method,
        "seed": result.sample_seed,
        "remainder_inclusion_probability": result.remainder_inclusion_probability,
        "sample_version": result.sample_version,
        "sample_size": len(result.papers),
        "window_start": result.window_start.isoformat(),
        "window_end": result.window_end.isoformat(),
        "created_at": result.generated_at.isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "CSV_FIELDNAMES",
    "DEFAULT_REMAINDER_SAMPLE_SIZE",
    "DEFAULT_SAMPLE_SEED",
    "DEFAULT_TOP_CENSUS_SIZE",
    "EVAL_SAMPLE_VERSION",
    "REMAINDER_SRS_COMPONENT",
    "SAMPLING_METHOD",
    "TOP_CENSUS_COMPONENT",
    "EvalSampleError",
    "EvalSampleResult",
    "SampledPaper",
    "build_eval_sample",
    "latest_ranking_run_id",
    "write_eval_sample_csv",
    "write_eval_sample_manifest",
]
