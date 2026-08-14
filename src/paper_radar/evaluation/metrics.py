"""Exact Precision@K plus Horvitz-Thompson-estimated corpus Recall@K.

This module is deliberately self-contained: it reads only the labeled CSV
(no database, no manifest) produced by
`paper_radar.evaluation.sampling.write_eval_sample_csv`.

Three different kinds of numbers come out of this module, and they must not
be confused with one another:

* **Exact** -- Precision@10/20/40. The top-40 census means every paper in
  those cutoffs is judged, so these are plain counts, not estimates.
* **Estimated** -- ``estimated_corpus_recall_at_10/20``. These extrapolate
  from a simple random sample of the remainder (ranks 41..N) using a
  Horvitz-Thompson estimator, reported with an approximate Wilson-interval
  confidence range. They are corpus-level estimates, not exact counts, and
  are named accordingly.
* **Not corpus-level** -- ``judged_pool_ndcg@10/20``. NDCG's ideal ranking is
  built only from the relevance grades actually observed in the 120-paper
  judged sample. A more relevant paper that was never sampled would be
  invisible to that ideal ranking, so this number describes ranking quality
  *within the judged pool* only, and must never be reported as corpus NDCG.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from paper_radar.evaluation.sampling import REMAINDER_SRS_COMPONENT, TOP_CENSUS_COMPONENT

REQUIRED_COLUMNS: tuple[str, ...] = (
    "paper_id",
    "lexical_rank",
    "relevance_0_3",
    "sample_component",
    "sampling_weight",
)
PRECISION_CUTOFFS: tuple[int, ...] = (10, 20, 40)
RECALL_CUTOFFS: tuple[int, ...] = (10, 20)
NDCG_CUTOFFS: tuple[int, ...] = (10, 20)
MUST_READ_RELEVANCE = 3
DEFAULT_CONFIDENCE = 0.95
_VALID_RELEVANCE_VALUES = (0, 1, 2, 3)
_VALID_COMPONENTS = (TOP_CENSUS_COMPONENT, REMAINDER_SRS_COMPONENT)
_WEIGHT_TOLERANCE = 1e-6


class EvalMetricsError(RuntimeError):
    """The labeled CSV is missing data required to compute metrics."""


@dataclass(frozen=True, slots=True)
class LabeledPaper:
    """One fully labeled row from the evaluation CSV."""

    paper_id: int
    lexical_rank: int
    relevance: int
    sample_component: str
    sampling_weight: float


@dataclass(frozen=True, slots=True)
class PrecisionAtK:
    """Exact precision at one rank cutoff within the fully judged census."""

    k: int
    relevant_count: int
    precision: float


@dataclass(frozen=True, slots=True)
class RemainderEstimate:
    """Horvitz-Thompson extrapolation of relevant-paper prevalence beyond rank 40."""

    n: int
    """Remainder sample size actually labeled."""
    r: int
    """Relevant (relevance == 3) papers found in the remainder sample."""
    m: float | None
    """Estimated remainder population size, derived from the rows' sampling_weight; `None` if n == 0."""
    p_hat: float | None
    r_top40: int
    r_hat_remainder: float | None
    r_hat_total: float | None
    wilson_low: float | None
    wilson_high: float | None
    r_total_low: float | None
    r_total_high: float | None
    confidence: float


@dataclass(frozen=True, slots=True)
class EstimatedRecallAtK:
    """Estimated corpus recall at one cutoff, with an approximate confidence interval."""

    k: int
    r_topk: int
    recall: float | None
    recall_ci_low: float | None
    recall_ci_high: float | None


@dataclass(frozen=True, slots=True)
class JudgedPoolNdcgAtK:
    """NDCG at one cutoff, computed only over the judged sample (not corpus-level)."""

    k: int
    ndcg: float


@dataclass(frozen=True, slots=True)
class EvalMetricsResult:
    """Aggregate metrics computed over a fully labeled top-census-plus-SRS sample."""

    labeled_count: int
    census_size: int
    relevance_counts: dict[int, int]
    precision: tuple[PrecisionAtK, ...]
    remainder: RemainderEstimate
    estimated_recall: tuple[EstimatedRecallAtK, ...]
    judged_pool_ndcg: tuple[JudgedPoolNdcgAtK, ...]


def read_labeled_papers(path: Path) -> list[LabeledPaper]:
    """Parse and validate every row of a manually labeled evaluation CSV.

    Every row must have a non-blank, integer `relevance_0_3` in `0..3`; this
    fails loudly rather than silently skipping unlabeled rows, since a
    skipped row inside a required cutoff window would silently corrupt
    Precision/Recall/NDCG.

    Uses `utf-8-sig` rather than plain `utf-8` because spreadsheet tools
    (Excel in particular) commonly re-save a "CSV UTF-8" export with a
    leading byte-order mark; under plain `utf-8` that BOM survives decoding
    as a literal U+FEFF glued onto the first header name, so the first
    required column (`paper_id`) silently fails an exact-match column check
    while every other column matches fine. `utf-8-sig` strips a BOM when
    present and is otherwise identical to `utf-8`, so it is safe for files
    without one too.
    """

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise EvalMetricsError(f"{path} has no header row")
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing_columns:
            raise EvalMetricsError(
                f"{path} is missing required column(s): {', '.join(missing_columns)}"
            )

        papers: list[LabeledPaper] = []
        errors: list[str] = []
        rank_source_line: dict[int, int] = {}
        for line_number, row in enumerate(reader, start=2):
            raw_relevance = (row.get("relevance_0_3") or "").strip()
            raw_rank = (row.get("lexical_rank") or "").strip()
            raw_paper_id = (row.get("paper_id") or "").strip()
            raw_component = (row.get("sample_component") or "").strip()
            raw_weight = (row.get("sampling_weight") or "").strip()

            if not raw_relevance:
                errors.append(f"line {line_number}: relevance_0_3 is blank")
                continue
            try:
                relevance = int(raw_relevance)
            except ValueError:
                errors.append(
                    f"line {line_number}: relevance_0_3 {raw_relevance!r} is not an integer"
                )
                continue
            if relevance not in _VALID_RELEVANCE_VALUES:
                errors.append(f"line {line_number}: relevance_0_3 {relevance} is not in 0..3")
                continue

            if raw_component not in _VALID_COMPONENTS:
                errors.append(
                    f"line {line_number}: sample_component {raw_component!r} must be one of "
                    f"{_VALID_COMPONENTS}"
                )
                continue

            try:
                rank = int(raw_rank)
                paper_id = int(raw_paper_id)
                weight = float(raw_weight)
            except ValueError:
                errors.append(
                    f"line {line_number}: paper_id/lexical_rank must be integers and "
                    "sampling_weight must be a number"
                )
                continue

            if rank in rank_source_line:
                errors.append(
                    f"line {line_number}: lexical_rank {rank} duplicates line {rank_source_line[rank]}"
                )
                continue
            rank_source_line[rank] = line_number
            papers.append(
                LabeledPaper(
                    paper_id=paper_id,
                    lexical_rank=rank,
                    relevance=relevance,
                    sample_component=raw_component,
                    sampling_weight=weight,
                )
            )

    if errors:
        shown = errors[:20]
        suffix = "\n..." if len(errors) > 20 else ""
        raise EvalMetricsError(
            f"{path} has {len(errors)} invalid row(s); label every row before scoring:\n"
            + "\n".join(shown)
            + suffix
        )
    if not papers:
        raise EvalMetricsError(f"{path} contains no labeled rows")
    return papers


def _dcg(relevances: Sequence[int]) -> float:
    """Discounted cumulative gain over relevances already in rank order."""

    return sum(
        (
            (2**relevance - 1) / math.log2(position + 1)
            for position, relevance in enumerate(relevances, start=1)
        ),
        start=0.0,
    )


def _wilson_interval(successes: int, trials: int, *, confidence: float) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial proportion.

    Preferred over a naive normal (Wald) interval because it stays well
    behaved at small counts, including `successes == 0` and
    `successes == trials`, which a Wald interval handles poorly.
    """

    if trials <= 0:
        raise ValueError("trials must be positive")
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p_hat = successes / trials
    denominator = 1 + z**2 / trials
    center = (p_hat + z**2 / (2 * trials)) / denominator
    margin = (z / denominator) * math.sqrt(p_hat * (1 - p_hat) / trials + z**2 / (4 * trials**2))
    return max(0.0, center - margin), min(1.0, center + margin)


def _safe_ratio(numerator: float, denominator: float | None) -> float | None:
    """Return `numerator / denominator`, clamped to [0, 1], or `None` if undefined."""

    if denominator is None or denominator <= 0:
        return None
    return min(1.0, max(0.0, numerator / denominator))


def _remainder_weight(remainder: Sequence[LabeledPaper]) -> float:
    """Return the single sampling weight shared by every remainder row.

    All remainder rows come from one uniform SRS draw, so they must carry an
    identical `sampling_weight` (== M/n). A mismatch means the CSV was
    hand-edited inconsistently with the sampling design.
    """

    weights = sorted({round(paper.sampling_weight, 6) for paper in remainder})
    if len(weights) > 1 and (weights[-1] - weights[0]) > _WEIGHT_TOLERANCE:
        raise EvalMetricsError(
            "remainder rows do not share a single sampling_weight, which the "
            f"top_census_plus_srs_remainder design requires (found {weights}); "
            "the CSV may have been edited inconsistently"
        )
    return weights[0]


def compute_metrics(
    papers: Sequence[LabeledPaper],
    *,
    precision_cutoffs: Sequence[int] = PRECISION_CUTOFFS,
    recall_cutoffs: Sequence[int] = RECALL_CUTOFFS,
    ndcg_cutoffs: Sequence[int] = NDCG_CUTOFFS,
    confidence: float = DEFAULT_CONFIDENCE,
) -> EvalMetricsResult:
    """Compute exact Precision@K, estimated corpus Recall@K, and judged-pool NDCG@K.

    Precision/Recall treat `relevance_0_3 == 3` as the must-read class, per
    the agreed evaluation protocol. NDCG uses the full 0-3 graded relevance.
    """

    census = [paper for paper in papers if paper.sample_component == TOP_CENSUS_COMPONENT]
    remainder = [paper for paper in papers if paper.sample_component == REMAINDER_SRS_COMPONENT]
    if not census:
        raise EvalMetricsError("no top_census rows found; cannot compute exact metrics")

    census_ranks_sorted = sorted(paper.lexical_rank for paper in census)
    expected_ranks = list(range(1, len(census) + 1))
    if census_ranks_sorted != expected_ranks:
        raise EvalMetricsError(
            "top_census rows do not form an unbroken 1..N run of ranks "
            f"(found ranks {census_ranks_sorted}); every census row must be present and labeled"
        )
    census_size = len(census)
    by_rank = {paper.lexical_rank: paper for paper in census}

    max_requested_cutoff = max((*precision_cutoffs, *recall_cutoffs, *ndcg_cutoffs), default=0)
    if max_requested_cutoff > census_size:
        raise EvalMetricsError(
            f"cannot compute metrics at cutoff {max_requested_cutoff}: only {census_size} "
            "top_census row(s) are labeled"
        )

    precision_results = tuple(
        _precision_at_k(by_rank, k=k, must_read=MUST_READ_RELEVANCE) for k in precision_cutoffs
    )

    n = len(remainder)
    r = sum(1 for paper in remainder if paper.relevance == MUST_READ_RELEVANCE)
    r_top40 = sum(1 for paper in census if paper.relevance == MUST_READ_RELEVANCE)

    remainder_estimate = _estimate_remainder(
        remainder, n=n, r=r, r_top40=r_top40, confidence=confidence
    )

    estimated_recall_results = tuple(
        _estimated_recall_at_k(by_rank, k=k, remainder=remainder_estimate) for k in recall_cutoffs
    )

    ideal_relevances_desc = sorted((paper.relevance for paper in papers), reverse=True)
    ndcg_results = tuple(
        _judged_pool_ndcg_at_k(by_rank, k=k, ideal_relevances_desc=ideal_relevances_desc)
        for k in ndcg_cutoffs
    )

    relevance_counts = {
        value: sum(1 for paper in papers if paper.relevance == value)
        for value in _VALID_RELEVANCE_VALUES
    }
    return EvalMetricsResult(
        labeled_count=len(papers),
        census_size=census_size,
        relevance_counts=relevance_counts,
        precision=precision_results,
        remainder=remainder_estimate,
        estimated_recall=estimated_recall_results,
        judged_pool_ndcg=ndcg_results,
    )


def _precision_at_k(by_rank: dict[int, LabeledPaper], *, k: int, must_read: int) -> PrecisionAtK:
    top_k = [by_rank[rank] for rank in range(1, k + 1)]
    relevant = sum(1 for paper in top_k if paper.relevance == must_read)
    return PrecisionAtK(k=k, relevant_count=relevant, precision=relevant / k)


def _estimate_remainder(
    remainder: Sequence[LabeledPaper],
    *,
    n: int,
    r: int,
    r_top40: int,
    confidence: float,
) -> RemainderEstimate:
    if n == 0:
        return RemainderEstimate(
            n=0,
            r=0,
            m=None,
            p_hat=None,
            r_top40=r_top40,
            r_hat_remainder=None,
            r_hat_total=None,
            wilson_low=None,
            wilson_high=None,
            r_total_low=None,
            r_total_high=None,
            confidence=confidence,
        )

    weight = _remainder_weight(remainder)
    m = weight * n
    p_hat = r / n
    r_hat_remainder = weight * r
    r_hat_total = r_top40 + r_hat_remainder
    wilson_low, wilson_high = _wilson_interval(r, n, confidence=confidence)
    r_total_low = r_top40 + m * wilson_low
    r_total_high = r_top40 + m * wilson_high

    return RemainderEstimate(
        n=n,
        r=r,
        m=m,
        p_hat=p_hat,
        r_top40=r_top40,
        r_hat_remainder=r_hat_remainder,
        r_hat_total=r_hat_total,
        wilson_low=wilson_low,
        wilson_high=wilson_high,
        r_total_low=r_total_low,
        r_total_high=r_total_high,
        confidence=confidence,
    )


def _estimated_recall_at_k(
    by_rank: dict[int, LabeledPaper],
    *,
    k: int,
    remainder: RemainderEstimate,
) -> EstimatedRecallAtK:
    r_topk = sum(1 for rank in range(1, k + 1) if by_rank[rank].relevance == MUST_READ_RELEVANCE)
    recall = _safe_ratio(r_topk, remainder.r_hat_total)
    # Higher total-relevant estimate -> lower recall, and vice versa.
    recall_ci_low = _safe_ratio(r_topk, remainder.r_total_high)
    recall_ci_high = _safe_ratio(r_topk, remainder.r_total_low)
    return EstimatedRecallAtK(
        k=k,
        r_topk=r_topk,
        recall=recall,
        recall_ci_low=recall_ci_low,
        recall_ci_high=recall_ci_high,
    )


def _judged_pool_ndcg_at_k(
    by_rank: dict[int, LabeledPaper],
    *,
    k: int,
    ideal_relevances_desc: Sequence[int],
) -> JudgedPoolNdcgAtK:
    top_k_relevances = [by_rank[rank].relevance for rank in range(1, k + 1)]
    dcg = _dcg(top_k_relevances)
    idcg = _dcg(ideal_relevances_desc[:k])
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return JudgedPoolNdcgAtK(k=k, ndcg=ndcg)


def format_report(csv_path: Path, result: EvalMetricsResult) -> str:
    """Render a human-readable summary suitable for CLI output."""

    remainder = result.remainder
    lines = [
        f"Evaluation metrics for {csv_path}",
        f"Labeled papers: {result.labeled_count} (top_census={result.census_size}, "
        f"remainder_srs={remainder.n})",
        "Relevance distribution: "
        + ", ".join(
            f"{value}={result.relevance_counts[value]}" for value in _VALID_RELEVANCE_VALUES
        ),
        "",
        "Exact metrics (top-40 census is fully judged):",
    ]
    for cutoff in result.precision:
        lines.append(
            f"  Precision@{cutoff.k}: {cutoff.precision:.3f} "
            f"({cutoff.relevant_count}/{cutoff.k} relevance==3)"
        )

    lines.append("")
    if remainder.n == 0:
        lines.append(
            "Estimated corpus recall: unavailable (remainder sample is empty; "
            "no basis to estimate relevance prevalence beyond the top-40 census)"
        )
    else:
        lines.append(
            "Estimated corpus recall (Horvitz-Thompson over an SRS remainder sample; "
            "APPROXIMATE, not exact -- see confidence interval):"
        )
        lines.append(
            f"  remainder: n={remainder.n}, r={remainder.r}, "
            f"p_hat={remainder.p_hat:.4f}, estimated M={remainder.m:.1f}"
        )
        lines.append(
            f"  R_hat_total (must-read papers in corpus) = {remainder.r_hat_total:.2f}  "
            f"[{remainder.r_total_low:.2f}, {remainder.r_total_high:.2f}] "
            f"({remainder.confidence:.0%} Wilson interval on remainder prevalence)"
        )
        for recall_cutoff in result.estimated_recall:
            value_text = "n/a" if recall_cutoff.recall is None else f"{recall_cutoff.recall:.3f}"
            ci_text = (
                "n/a"
                if recall_cutoff.recall_ci_low is None or recall_cutoff.recall_ci_high is None
                else f"[{recall_cutoff.recall_ci_low:.3f}, {recall_cutoff.recall_ci_high:.3f}]"
            )
            lines.append(
                f"  estimated_corpus_recall_at_{recall_cutoff.k}: {value_text}  (95% CI: {ci_text})"
            )

    lines.append("")
    lines.append(
        "Judged-pool NDCG (NOT corpus-level NDCG -- IDCG is built only from the "
        f"{result.labeled_count} judged papers; a more relevant unjudged paper would be "
        "invisible to it):"
    )
    for ndcg_cutoff in result.judged_pool_ndcg:
        lines.append(f"  judged_pool_ndcg@{ndcg_cutoff.k}: {ndcg_cutoff.ndcg:.3f}")

    return "\n".join(lines).rstrip("\n")


__all__ = [
    "DEFAULT_CONFIDENCE",
    "MUST_READ_RELEVANCE",
    "NDCG_CUTOFFS",
    "PRECISION_CUTOFFS",
    "RECALL_CUTOFFS",
    "REQUIRED_COLUMNS",
    "EstimatedRecallAtK",
    "EvalMetricsError",
    "EvalMetricsResult",
    "JudgedPoolNdcgAtK",
    "LabeledPaper",
    "PrecisionAtK",
    "RemainderEstimate",
    "compute_metrics",
    "format_report",
    "read_labeled_papers",
]
