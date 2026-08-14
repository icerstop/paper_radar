"""Explicit application errors with retry semantics where applicable."""

from enum import Enum


class PaperRadarError(Exception):
    """Base class for errors raised intentionally by Paper Radar."""


class NormalizationError(PaperRadarError, ValueError):
    """A source value cannot be converted to a canonical representation."""


class InvalidStateTransition(PaperRadarError):
    """A requested paper lifecycle transition is not allowed."""

    def __init__(self, current: str | Enum, target: str | Enum) -> None:
        self.current = str(current.value if isinstance(current, Enum) else current)
        self.target = str(target.value if isinstance(target, Enum) else target)
        super().__init__(f"invalid paper state transition: {self.current} -> {self.target}")


class SourceError(PaperRadarError):
    """Base error for one external source operation."""

    default_retryable = False

    def __init__(
        self,
        message: str,
        *,
        source: str = "unknown",
        retryable: bool | None = None,
        status_code: int | None = None,
    ) -> None:
        self.source = source
        self.retryable = self.default_retryable if retryable is None else retryable
        self.status_code = status_code
        super().__init__(message)


class SourceUnavailable(SourceError):
    """A source cannot currently serve a request."""

    default_retryable = True


class SourceRateLimited(SourceError):
    """A source rejected a request because its rate limit was reached."""

    default_retryable = True

    def __init__(
        self,
        message: str,
        *,
        source: str = "unknown",
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        self.retry_after = retry_after
        super().__init__(message, source=source, status_code=status_code)


class SourceParseError(SourceError):
    """A source response cannot be parsed into its documented shape."""


class SourceRequestError(SourceError):
    """A source permanently rejected a request, such as a terminal HTTP 4xx."""

    def __init__(
        self,
        message: str,
        *,
        source: str = "unknown",
        status_code: int | None = None,
        response_body: str | None = None,
    ) -> None:
        self.response_body = response_body
        super().__init__(message, source=source, status_code=status_code)


class FullTextUnavailable(PaperRadarError):
    """No lawful, usable full-text representation is available."""


class FullTextParseError(PaperRadarError):
    """A retrieved full-text artifact could not be parsed."""


class LLMValidationError(PaperRadarError):
    """An LLM response did not satisfy its required typed schema."""


class EvidenceValidationError(PaperRadarError):
    """An analysis item refers to missing or unsupported evidence."""


__all__ = [
    "EvidenceValidationError",
    "FullTextParseError",
    "FullTextUnavailable",
    "InvalidStateTransition",
    "LLMValidationError",
    "NormalizationError",
    "PaperRadarError",
    "SourceError",
    "SourceParseError",
    "SourceRateLimited",
    "SourceRequestError",
    "SourceUnavailable",
]
