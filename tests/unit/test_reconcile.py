"""Tests for conservative cross-provider metadata reconciliation."""

from datetime import UTC, datetime

from paper_radar.ingestion.reconcile import (
    author_overlap,
    compatibility,
    is_severe_contradiction,
    is_strict_title_author_match,
)


def test_strict_fallback_accepts_normalized_title_and_compatible_authors() -> None:
    signals = compatibility(
        existing_title="Authorship Verification: A Cross-Domain Study",
        existing_authors=["Ada Example", "Jan Testowy"],
        existing_published_at=datetime(2025, 12, 20, tzinfo=UTC),
        incoming_title="Authorship verification — a cross domain study",
        incoming_authors=["A. Example", "J. Testowy"],
        incoming_published_at=datetime(2026, 1, 5, tzinfo=UTC),
    )

    assert signals.title_similarity == 1
    assert signals.author_overlap == 1
    assert is_strict_title_author_match(signals)


def test_similar_title_with_different_authors_is_not_a_fallback_match() -> None:
    signals = compatibility(
        existing_title="Authorship Verification with Style Embeddings",
        existing_authors=["Alice Smith"],
        existing_published_at=datetime(2026, 8, 1, tzinfo=UTC),
        incoming_title="Authorship Verification with Style Embeddings",
        incoming_authors=["Bob Jones"],
        incoming_published_at=datetime(2026, 8, 2, tzinfo=UTC),
    )

    assert signals.title_similarity == 1
    assert signals.author_overlap == 0
    assert not is_strict_title_author_match(signals)


def test_unrelated_title_and_authors_are_a_severe_identifier_contradiction() -> None:
    signals = compatibility(
        existing_title="Authorship Attribution for Historical Letters",
        existing_authors=["Ada Example"],
        existing_published_at=None,
        incoming_title="Protein Folding with Diffusion Models",
        incoming_authors=["Bob Jones"],
        incoming_published_at=None,
    )

    assert is_severe_contradiction(signals)


def test_missing_author_evidence_does_not_create_a_false_contradiction() -> None:
    signals = compatibility(
        existing_title="Authorship Attribution",
        existing_authors=[],
        existing_published_at=None,
        incoming_title="A Completely Different Title",
        incoming_authors=["Known Author"],
        incoming_published_at=None,
    )

    assert signals.author_overlap is None
    assert not is_severe_contradiction(signals)


def test_extreme_title_contradiction_is_rejected_even_without_authors() -> None:
    signals = compatibility(
        existing_title="Deterministic Authorship Verification for Neural Text",
        existing_authors=["Ada Example"],
        existing_published_at=None,
        incoming_title="Quantum Spectroscopy of Distant Galaxies",
        incoming_authors=[],
        incoming_published_at=None,
    )

    assert signals.title_similarity < 0.2
    assert signals.author_overlap is None
    assert is_severe_contradiction(signals)


def test_author_overlap_uses_surnames_but_not_title_evidence() -> None:
    assert author_overlap(["Jane Q. Doe", "John Smith"], ["J. Doe"]) == 1


def test_author_overlap_does_not_match_different_given_names_by_surname_alone() -> None:
    assert author_overlap(["John Smith"], ["Alice Smith"]) == 0
    assert author_overlap(["John Smith"], ["Jean Smith"]) == 0


def test_common_surname_does_not_enable_title_fallback() -> None:
    signals = compatibility(
        existing_title="Authorship Verification with Style Embeddings",
        existing_authors=["John Smith"],
        existing_published_at=datetime(2026, 8, 1, tzinfo=UTC),
        incoming_title="Authorship Verification with Style Embeddings",
        incoming_authors=["Alice Smith"],
        incoming_published_at=datetime(2026, 8, 1, tzinfo=UTC),
    )

    assert signals.author_overlap == 0
    assert not is_strict_title_author_match(signals)
