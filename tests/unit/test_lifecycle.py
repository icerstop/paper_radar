"""Tests for the strict lifecycle graph and UTC domain timestamps."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from paper_radar.domain.enums import PaperStatus, PublicationStatus
from paper_radar.domain.errors import InvalidStateTransition
from paper_radar.domain.lifecycle import can_transition, validate_transition
from paper_radar.domain.models import IngestionRunResult, PaperRecord


def test_forward_lifecycle_transition_is_valid() -> None:
    assert can_transition(PaperStatus.DISCOVERED, PaperStatus.NORMALIZED)
    validate_transition(PaperStatus.QUEUED, PaperStatus.SELECTED)


def test_lifecycle_cannot_skip_or_move_backwards() -> None:
    assert not can_transition(PaperStatus.DISCOVERED, PaperStatus.PROCESSED)
    with pytest.raises(InvalidStateTransition, match="PROCESSED -> QUEUED"):
        validate_transition(PaperStatus.PROCESSED, PaperStatus.QUEUED)


def test_retryable_failure_can_restart_but_permanent_failure_is_terminal() -> None:
    assert can_transition(PaperStatus.FAILED_RETRYABLE, PaperStatus.DISCOVERED)
    assert not can_transition(PaperStatus.FAILED_PERMANENT, PaperStatus.DISCOVERED)


def test_paper_record_requires_aware_timestamp_and_converts_to_utc() -> None:
    offset = timezone(timedelta(hours=2))
    paper = PaperRecord(
        title="Paper",
        source_name="arxiv",
        source_record_id="2408.12345v1",
        arxiv_id="2408.12345",
        arxiv_version=1,
        published_at=datetime(2026, 8, 14, 12, tzinfo=offset),
        publication_status=PublicationStatus.PREPRINT,
    )

    assert paper.published_at == datetime(2026, 8, 14, 10, tzinfo=UTC)

    with pytest.raises(ValidationError, match="timezone-aware"):
        PaperRecord(
            title="Paper",
            source_name="arxiv",
            source_record_id="2408.12345v1",
            published_at=datetime(2026, 8, 14, 12),
        )


def test_domain_models_forbid_extra_fields_and_use_independent_factories() -> None:
    first = PaperRecord(title="First", source_name="arxiv", source_record_id="1")
    second = PaperRecord(title="Second", source_name="arxiv", source_record_id="2")
    first.authors.append("Ada")

    assert second.authors == []
    assert IngestionRunResult().started_at.tzinfo is UTC

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PaperRecord(
            title="Paper",
            source_name="arxiv",
            source_record_id="1",
            unexpected=True,
        )
