"""Stable enumerations shared by the domain and persistence layers."""

from enum import StrEnum


class PaperStatus(StrEnum):
    """The explicit paper lifecycle states from the product specification."""

    DISCOVERED = "DISCOVERED"
    NORMALIZED = "NORMALIZED"
    ENRICHED = "ENRICHED"
    SCORED = "SCORED"
    QUEUED = "QUEUED"
    SELECTED = "SELECTED"
    ANALYZING = "ANALYZING"
    ANALYZED = "ANALYZED"
    READY_TO_WRITE = "READY_TO_WRITE"
    POST_DRAFTED = "POST_DRAFTED"
    PROCESSED = "PROCESSED"
    SKIPPED = "SKIPPED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    FAILED_PERMANENT = "FAILED_PERMANENT"


# A descriptive compatibility alias for callers that prefer the longer name.
PaperLifecycleStatus = PaperStatus


class RunStatus(StrEnum):
    """Outcome of a complete ingestion run."""

    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"


class PublicationStatus(StrEnum):
    """Publication maturity or integrity state known from source metadata."""

    UNKNOWN = "UNKNOWN"
    PREPRINT = "PREPRINT"
    PUBLISHED = "PUBLISHED"
    RETRACTED = "RETRACTED"


class IdentifierNamespace(StrEnum):
    """Namespaces accepted by the canonical identifier mapping table."""

    ARXIV = "arxiv"
    DOI = "doi"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    OPENALEX = "openalex"
    ACL = "acl"
    HF = "hf"


class UpsertAction(StrEnum):
    """Persistence action taken for one normalized source record."""

    INSERTED = "INSERTED"
    UPDATED = "UPDATED"
    DEDUPLICATED = "DEDUPLICATED"


__all__ = [
    "IdentifierNamespace",
    "PaperLifecycleStatus",
    "PaperStatus",
    "PublicationStatus",
    "RunStatus",
    "UpsertAction",
]
