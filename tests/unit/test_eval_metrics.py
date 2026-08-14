"""Unit tests for exact Precision@K and Horvitz-Thompson-estimated Recall@K."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from paper_radar.evaluation.metrics import (
    EvalMetricsError,
    LabeledPaper,
    compute_metrics,
    format_report,
    read_labeled_papers,
)
from paper_radar.evaluation.sampling import REMAINDER_SRS_COMPONENT, TOP_CENSUS_COMPONENT

_FIELDNAMES = ("paper_id", "lexical_rank", "relevance_0_3", "sample_component", "sampling_weight")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _row(
    rank: int,
    relevance: int | str,
    *,
    component: str = TOP_CENSUS_COMPONENT,
    weight: float = 1.0,
    paper_id: int | None = None,
) -> dict[str, str]:
    return {
        "paper_id": str(paper_id if paper_id is not None else rank),
        "lexical_rank": str(rank),
        "relevance_0_3": str(relevance),
        "sample_component": component,
        "sampling_weight": str(weight),
    }


def _census_papers(*, size: int, relevant_ranks: set[int]) -> list[LabeledPaper]:
    return [
        LabeledPaper(
            paper_id=rank,
            lexical_rank=rank,
            relevance=3 if rank in relevant_ranks else 0,
            sample_component=TOP_CENSUS_COMPONENT,
            sampling_weight=1.0,
        )
        for rank in range(1, size + 1)
    ]


def _remainder_papers(
    *, offset: int, count: int, relevant_count: int, weight: float
) -> list[LabeledPaper]:
    return [
        LabeledPaper(
            paper_id=1000 + index,
            lexical_rank=offset + index,
            relevance=3 if index < relevant_count else 0,
            sample_component=REMAINDER_SRS_COMPONENT,
            sampling_weight=weight,
        )
        for index in range(count)
    ]


# --- CSV parsing --------------------------------------------------------


def test_read_labeled_papers_rejects_blank_relevance(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 3), _row(2, "")])

    with pytest.raises(EvalMetricsError, match="relevance_0_3 is blank"):
        read_labeled_papers(path)


def test_read_labeled_papers_rejects_out_of_range_relevance(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 4)])

    with pytest.raises(EvalMetricsError, match=r"not in 0\.\.3"):
        read_labeled_papers(path)


def test_read_labeled_papers_rejects_non_integer_relevance(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, "maybe")])

    with pytest.raises(EvalMetricsError, match="is not an integer"):
        read_labeled_papers(path)


def test_read_labeled_papers_rejects_duplicate_ranks(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 3, paper_id=1), _row(1, 2, paper_id=2)])

    with pytest.raises(EvalMetricsError, match="duplicates"):
        read_labeled_papers(path)


def test_read_labeled_papers_rejects_unknown_sample_component(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 3, component="high")])

    with pytest.raises(EvalMetricsError, match="sample_component"):
        read_labeled_papers(path)


def test_read_labeled_papers_requires_known_columns(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("paper_id,lexical_rank\n1,1\n", encoding="utf-8")

    with pytest.raises(EvalMetricsError, match="missing required column"):
        read_labeled_papers(path)


def test_read_labeled_papers_tolerates_a_leading_byte_order_mark(tmp_path: Path) -> None:
    # Regression test: Excel's "CSV UTF-8" export commonly prepends a BOM.
    # Reading that with plain utf-8 glues U+FEFF onto the first header cell
    # ("paper_id" becomes "﻿paper_id"), which used to fail the exact
    # column-name check for paper_id specifically while every other column
    # matched fine.
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 3)])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    papers = read_labeled_papers(path)

    assert papers == [
        LabeledPaper(
            paper_id=1,
            lexical_rank=1,
            relevance=3,
            sample_component=TOP_CENSUS_COMPONENT,
            sampling_weight=1.0,
        )
    ]


def test_read_labeled_papers_accepts_a_fully_labeled_csv(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    _write_csv(path, [_row(1, 3), _row(2, 0, component=REMAINDER_SRS_COMPONENT, weight=2.5)])

    papers = read_labeled_papers(path)

    assert papers == [
        LabeledPaper(
            paper_id=1,
            lexical_rank=1,
            relevance=3,
            sample_component=TOP_CENSUS_COMPONENT,
            sampling_weight=1.0,
        ),
        LabeledPaper(
            paper_id=2,
            lexical_rank=2,
            relevance=0,
            sample_component=REMAINDER_SRS_COMPONENT,
            sampling_weight=2.5,
        ),
    ]


# --- Exact Precision@K ---------------------------------------------------


def test_exact_precision_at_10_20_40() -> None:
    census = _census_papers(size=40, relevant_ranks=set(range(1, 11)))  # top 10 are must-read

    result = compute_metrics(census)

    by_k = {cutoff.k: cutoff for cutoff in result.precision}
    assert by_k[10].relevant_count == 10
    assert by_k[10].precision == pytest.approx(1.0)
    assert by_k[20].relevant_count == 10
    assert by_k[20].precision == pytest.approx(0.5)
    assert by_k[40].relevant_count == 10
    assert by_k[40].precision == pytest.approx(0.25)


def test_precision_requires_full_census_coverage() -> None:
    census = _census_papers(size=39, relevant_ranks=set())  # rank 40 missing

    with pytest.raises(EvalMetricsError, match="only 39 top_census row"):
        compute_metrics(census)


def test_compute_metrics_requires_at_least_one_census_row() -> None:
    remainder = _remainder_papers(offset=41, count=10, relevant_count=0, weight=8.0)

    with pytest.raises(EvalMetricsError, match="no top_census rows"):
        compute_metrics(remainder)


# --- Horvitz-Thompson recall estimate ------------------------------------


def test_ht_total_relevant_estimate_and_estimated_recall() -> None:
    # 2 must-read papers in the top-40 census (both inside top-10).
    census = _census_papers(size=40, relevant_ranks={1, 2})
    # Remainder: n=80, r=4 relevant, weight = M/n = 2837/80 (matches production defaults' shape).
    weight = 2837 / 80
    remainder = _remainder_papers(offset=41, count=80, relevant_count=4, weight=weight)

    result = compute_metrics(census + remainder)

    assert result.remainder.n == 80
    assert result.remainder.r == 4
    assert result.remainder.r_top40 == 2
    assert result.remainder.r_hat_remainder == pytest.approx(weight * 4)
    assert result.remainder.r_hat_total == pytest.approx(2 + weight * 4)

    by_k = {cutoff.k: cutoff for cutoff in result.estimated_recall}
    assert by_k[10].r_topk == 2
    assert by_k[10].recall == pytest.approx(2 / (2 + weight * 4))
    assert by_k[20].r_topk == 2
    assert by_k[20].recall == pytest.approx(2 / (2 + weight * 4))


def test_estimated_recall_zero_denominator_is_reported_as_none() -> None:
    # No must-read papers anywhere (census or remainder) -> R_hat_total == 0,
    # so the point recall estimate is a genuine 0/0 and must be reported as
    # explicitly undefined rather than silently coerced to 0.0 or 1.0.
    census = _census_papers(size=40, relevant_ranks=set())
    remainder = _remainder_papers(offset=41, count=80, relevant_count=0, weight=2837 / 80)

    result = compute_metrics(census + remainder)

    assert result.remainder.r_hat_total == pytest.approx(0.0)
    assert all(cutoff.recall is None for cutoff in result.estimated_recall)
    # r_topK is also 0 here, so the CI bounds (r_topK / R_total_{low,high})
    # are well-defined wherever R_total_{low,high} is nonzero; only the
    # genuinely undefined 0/0 endpoint (R_total_low == 0) must be None.
    for cutoff in result.estimated_recall:
        assert cutoff.recall_ci_low is None or cutoff.recall_ci_low == pytest.approx(0.0)
        assert cutoff.recall_ci_high is None or cutoff.recall_ci_high == pytest.approx(0.0)


def test_recall_is_unavailable_when_remainder_sample_is_empty() -> None:
    census = _census_papers(size=40, relevant_ranks={1})

    result = compute_metrics(census)

    assert result.remainder.n == 0
    assert result.remainder.r_hat_total is None
    assert all(cutoff.recall is None for cutoff in result.estimated_recall)
    assert "unavailable" in format_report(Path("sample.csv"), result)


# --- Wilson interval edge cases -------------------------------------------


def test_wilson_interval_r_equals_zero_gives_a_nonzero_upper_bound() -> None:
    census = _census_papers(size=40, relevant_ranks={1})
    remainder = _remainder_papers(offset=41, count=80, relevant_count=0, weight=2837 / 80)

    result = compute_metrics(census + remainder)

    assert result.remainder.r == 0
    assert result.remainder.wilson_low == pytest.approx(0.0)
    assert result.remainder.wilson_high is not None
    assert result.remainder.wilson_high > 0.0
    # A wider-than-zero interval means the recall lower bound must be finite
    # and strictly below the point estimate.
    recall_at_10 = next(cutoff for cutoff in result.estimated_recall if cutoff.k == 10)
    assert recall_at_10.recall_ci_low is not None
    assert recall_at_10.recall_ci_low <= recall_at_10.recall  # type: ignore[operator]


def test_wilson_interval_all_remainder_papers_relevant() -> None:
    census = _census_papers(size=40, relevant_ranks={1, 2})
    remainder = _remainder_papers(offset=41, count=80, relevant_count=80, weight=2837 / 80)

    result = compute_metrics(census + remainder)

    assert result.remainder.r == 80
    assert result.remainder.wilson_high == pytest.approx(1.0, abs=1e-6)
    assert result.remainder.wilson_low is not None
    assert result.remainder.wilson_low < 1.0
    # Recall's point estimate must stay within [0, 1] even though the raw
    # ratio could otherwise nominally exceed 1.
    for cutoff in result.estimated_recall:
        assert cutoff.recall is not None
        assert 0.0 <= cutoff.recall <= 1.0


def test_inconsistent_remainder_weights_are_rejected() -> None:
    census = _census_papers(size=40, relevant_ranks=set())
    remainder = _remainder_papers(offset=41, count=10, relevant_count=0, weight=8.0)
    tampered = remainder[:5] + [
        LabeledPaper(
            paper_id=paper.paper_id,
            lexical_rank=paper.lexical_rank,
            relevance=paper.relevance,
            sample_component=paper.sample_component,
            sampling_weight=99.0,
        )
        for paper in remainder[5:]
    ]

    with pytest.raises(EvalMetricsError, match="do not share a single sampling_weight"):
        compute_metrics(census + tampered)


# --- NDCG labeling ---------------------------------------------------------


def test_ndcg_is_labeled_as_judged_pool_not_corpus_level() -> None:
    census = _census_papers(size=40, relevant_ranks={1, 2, 3})

    result = compute_metrics(census)
    report = format_report(Path("sample.csv"), result)

    assert result.judged_pool_ndcg
    assert "judged_pool_ndcg@10" in report
    assert "judged_pool_ndcg@20" in report
    assert "NOT corpus-level NDCG" in report
    # The bare, unqualified label must never appear on its own.
    assert "NDCG@10" not in report
    assert "NDCG@20" not in report


def test_format_report_includes_exact_and_estimated_sections() -> None:
    census = _census_papers(size=40, relevant_ranks={1, 2})
    remainder = _remainder_papers(offset=41, count=80, relevant_count=3, weight=2837 / 80)

    report = format_report(Path("sample.csv"), compute_metrics(census + remainder))

    assert "Exact metrics" in report
    assert "Precision@10" in report
    assert "Precision@20" in report
    assert "Precision@40" in report
    assert "estimated_corpus_recall_at_10" in report
    assert "estimated_corpus_recall_at_20" in report
    assert "APPROXIMATE" in report
