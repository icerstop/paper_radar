"""Explicit validation for paper lifecycle transitions."""

from collections.abc import Mapping

from paper_radar.domain.enums import PaperStatus
from paper_radar.domain.errors import InvalidStateTransition

_FAILED_STATES = frozenset(
    {
        PaperStatus.FAILED_RETRYABLE,
        PaperStatus.FAILED_PERMANENT,
    }
)

LIFECYCLE_TRANSITIONS: Mapping[PaperStatus, frozenset[PaperStatus]] = {
    PaperStatus.DISCOVERED: frozenset({PaperStatus.NORMALIZED}) | _FAILED_STATES,
    PaperStatus.NORMALIZED: frozenset({PaperStatus.ENRICHED}) | _FAILED_STATES,
    PaperStatus.ENRICHED: frozenset({PaperStatus.SCORED}) | _FAILED_STATES,
    PaperStatus.SCORED: frozenset({PaperStatus.QUEUED}) | _FAILED_STATES,
    PaperStatus.QUEUED: frozenset({PaperStatus.SELECTED, PaperStatus.SKIPPED}) | _FAILED_STATES,
    PaperStatus.SELECTED: frozenset({PaperStatus.ANALYZING, PaperStatus.SKIPPED}) | _FAILED_STATES,
    PaperStatus.ANALYZING: frozenset({PaperStatus.ANALYZED}) | _FAILED_STATES,
    PaperStatus.ANALYZED: frozenset({PaperStatus.READY_TO_WRITE}) | _FAILED_STATES,
    PaperStatus.READY_TO_WRITE: frozenset({PaperStatus.POST_DRAFTED}) | _FAILED_STATES,
    PaperStatus.POST_DRAFTED: frozenset({PaperStatus.PROCESSED}) | _FAILED_STATES,
    PaperStatus.PROCESSED: frozenset(),
    PaperStatus.SKIPPED: frozenset(),
    PaperStatus.FAILED_RETRYABLE: frozenset({PaperStatus.DISCOVERED}),
    PaperStatus.FAILED_PERMANENT: frozenset(),
}


def allowed_transitions(status: PaperStatus | str) -> frozenset[PaperStatus]:
    """Return the explicitly allowed targets for ``status``."""

    return LIFECYCLE_TRANSITIONS[PaperStatus(status)]


def can_transition(current: PaperStatus | str, target: PaperStatus | str) -> bool:
    """Return whether a state change is present in the lifecycle graph."""

    current_status = PaperStatus(current)
    target_status = PaperStatus(target)
    return target_status in LIFECYCLE_TRANSITIONS[current_status]


def is_valid_transition(current: PaperStatus | str, target: PaperStatus | str) -> bool:
    """Compatibility name for :func:`can_transition`."""

    return can_transition(current, target)


def validate_transition(current: PaperStatus | str, target: PaperStatus | str) -> None:
    """Raise :class:`InvalidStateTransition` unless the change is allowed."""

    current_status = PaperStatus(current)
    target_status = PaperStatus(target)
    if target_status not in LIFECYCLE_TRANSITIONS[current_status]:
        raise InvalidStateTransition(current_status, target_status)


__all__ = [
    "LIFECYCLE_TRANSITIONS",
    "allowed_transitions",
    "can_transition",
    "is_valid_transition",
    "validate_transition",
]
