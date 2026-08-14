"""Public domain API for Paper Radar."""

from paper_radar.domain.enums import (
    IdentifierNamespace,
    PaperLifecycleStatus,
    PaperStatus,
    PublicationStatus,
    RunStatus,
    UpsertAction,
)
from paper_radar.domain.errors import (
    EvidenceValidationError,
    FullTextParseError,
    FullTextUnavailable,
    InvalidStateTransition,
    LLMValidationError,
    NormalizationError,
    PaperRadarError,
    SourceError,
    SourceParseError,
    SourceRateLimited,
    SourceRequestError,
    SourceUnavailable,
)
from paper_radar.domain.lifecycle import (
    LIFECYCLE_TRANSITIONS,
    allowed_transitions,
    can_transition,
    is_valid_transition,
    validate_transition,
)
from paper_radar.domain.models import (
    IngestionRunResult,
    PaperRecord,
    ProviderRecordRejection,
    utc_now,
)

__all__ = [
    "LIFECYCLE_TRANSITIONS",
    "EvidenceValidationError",
    "FullTextParseError",
    "FullTextUnavailable",
    "IdentifierNamespace",
    "IngestionRunResult",
    "InvalidStateTransition",
    "LLMValidationError",
    "NormalizationError",
    "PaperLifecycleStatus",
    "PaperRadarError",
    "PaperRecord",
    "PaperStatus",
    "ProviderRecordRejection",
    "PublicationStatus",
    "RunStatus",
    "SourceError",
    "SourceParseError",
    "SourceRateLimited",
    "SourceRequestError",
    "SourceUnavailable",
    "UpsertAction",
    "allowed_transitions",
    "can_transition",
    "is_valid_transition",
    "utc_now",
    "validate_transition",
]
