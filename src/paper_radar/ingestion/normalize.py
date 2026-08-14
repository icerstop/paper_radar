"""Deterministic normalization for source metadata and identifiers."""

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from paper_radar.domain.errors import NormalizationError

_ARXIV_PREFIX_RE = re.compile(r"^arxiv\s*:\s*", flags=re.IGNORECASE)
_ARXIV_URL_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_ARXIV_NEW_RE = re.compile(
    r"^(?P<year_month>\d{4})\.(?P<serial>\d{4,5})"
    r"(?:v(?P<version>[1-9]\d*))?$",
    flags=re.IGNORECASE,
)
_ARXIV_LEGACY_RE = re.compile(
    r"^(?P<archive>[a-z][a-z0-9-]*)(?:\.(?P<subject>[a-z]{2}))?/"
    r"(?P<year_month>\d{4})(?P<serial>\d{3})(?:v(?P<version>[1-9]\d*))?$",
    flags=re.IGNORECASE,
)

_DOI_PREFIX_RE = re.compile(r"^doi\s*:\s*", flags=re.IGNORECASE)
_DOI_RESOLVER_RE = re.compile(
    r"^(?:(?P<scheme>https?)://)?(?:(?:dx|www)\.)?doi\.org/",
    flags=re.IGNORECASE,
)
_DOI_RE = re.compile(
    r"^10\.\d{4,9}/[-._;()/:+a-z0-9]+$",
    flags=re.IGNORECASE,
)

_OPENALEX_ID_RE = re.compile(r"^W[1-9]\d*$", flags=re.IGNORECASE)
_SEMANTIC_SCHOLAR_ID_RE = re.compile(r"^[0-9a-f]{40}$", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ArxivIdentifier:
    """Canonical base ID plus an optional source version."""

    base_id: str
    version: int | None = None

    @property
    def versioned_id(self) -> str:
        """Return the normalized source ID, retaining a version when supplied."""

        if self.version is None:
            return self.base_id
        return f"{self.base_id}v{self.version}"


def _require_string(value: object, *, kind: str) -> str:
    if not isinstance(value, str):
        raise NormalizationError(f"{kind} must be a string")
    return value


def normalize_whitespace(value: str) -> str:
    """Apply Unicode NFKC and collapse all repeated whitespace."""

    text = _require_string(value, kind="text")
    return " ".join(unicodedata.normalize("NFKC", text).split())


def normalize_text(value: str) -> str:
    """Normalize display text without changing its case or punctuation."""

    return normalize_whitespace(value)


def normalize_title(value: str) -> str:
    """Create a deterministic NFKC/casefolded/punctuation-free title."""

    text = unicodedata.normalize("NFKC", _require_string(value, kind="title")).casefold()
    without_punctuation = "".join(
        " " if unicodedata.category(character).startswith("P") else character for character in text
    )
    return " ".join(without_punctuation.split())


def title_fingerprint(value: str) -> str:
    """Return the exact title representation used for deterministic matching."""

    return normalize_title(value)


def _extract_arxiv_candidate(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip()
    if not text:
        raise NormalizationError("arXiv identifier must not be empty")

    if _ARXIV_PREFIX_RE.match(text) is not None:
        return _ARXIV_PREFIX_RE.sub("", text, count=1)

    url_text = text
    if re.match(r"^(?:(?:www|export)\.)?arxiv\.org/", url_text, flags=re.IGNORECASE):
        url_text = f"https://{url_text}"

    parsed = urlsplit(url_text)
    if parsed.scheme:
        if parsed.scheme.casefold() not in {"http", "https"}:
            raise NormalizationError(f"unsupported arXiv URL scheme: {parsed.scheme!r}")
        if parsed.hostname is None or parsed.hostname.casefold() not in _ARXIV_URL_HOSTS:
            raise NormalizationError("arXiv URL must use an arxiv.org host")
        if parsed.query or parsed.fragment:
            raise NormalizationError("arXiv URL must not contain a query or fragment")

        path_match = re.fullmatch(r"/(?:abs|pdf)/(.+)", parsed.path, flags=re.IGNORECASE)
        if path_match is None:
            raise NormalizationError("arXiv URL must use an /abs/ or /pdf/ path")
        candidate = unquote(path_match.group(1))
        if candidate.casefold().endswith(".pdf"):
            candidate = candidate[:-4]
        return candidate

    return text


def _validate_year_month(value: str) -> None:
    month = int(value[2:])
    if month < 1 or month > 12:
        raise NormalizationError(f"invalid arXiv year/month component: {value!r}")


def _validate_modern_arxiv_id(*, year_month: str, serial: str) -> None:
    _validate_year_month(year_month)
    numeric_year_month = int(year_month)
    expected_width = 4 if 704 <= numeric_year_month <= 1412 else 5
    if numeric_year_month < 704 or len(serial) != expected_width or int(serial) == 0:
        raise NormalizationError(
            f"invalid modern arXiv identifier components: {year_month}.{serial}"
        )


def _validate_legacy_arxiv_id(*, year_month: str, serial: str) -> None:
    _validate_year_month(year_month)
    numeric_year_month = int(year_month)
    is_legacy_period = numeric_year_month >= 9107 or numeric_year_month <= 703
    if not is_legacy_period or int(serial) == 0:
        raise NormalizationError(
            f"invalid legacy arXiv identifier components: {year_month}{serial}"
        )


def parse_arxiv_id(value: str) -> ArxivIdentifier:
    """Parse raw, prefixed, abstract-URL, or PDF-URL arXiv identifiers.

    Both modern IDs (``2408.12345v2``) and legacy IDs
    (``hep-th/9901001v2``) are supported. Version zero and malformed suffixes
    are rejected rather than silently discarded.
    """

    candidate = _extract_arxiv_candidate(_require_string(value, kind="arXiv identifier"))
    if any(character.isspace() for character in candidate):
        raise NormalizationError("arXiv identifier must not contain whitespace")

    modern_match = _ARXIV_NEW_RE.fullmatch(candidate)
    if modern_match is not None:
        year_month = modern_match.group("year_month")
        serial = modern_match.group("serial")
        _validate_modern_arxiv_id(year_month=year_month, serial=serial)
        version_text = modern_match.group("version")
        return ArxivIdentifier(
            base_id=f"{year_month}.{serial}",
            version=int(version_text) if version_text is not None else None,
        )

    legacy_match = _ARXIV_LEGACY_RE.fullmatch(candidate)
    if legacy_match is not None:
        year_month = legacy_match.group("year_month")
        serial = legacy_match.group("serial")
        _validate_legacy_arxiv_id(year_month=year_month, serial=serial)
        version_text = legacy_match.group("version")
        archive = legacy_match.group("archive").casefold()
        subject = legacy_match.group("subject")
        legacy_prefix = archive if subject is None else f"{archive}.{subject.upper()}"
        base_id = f"{legacy_prefix}/{year_month}{serial}"
        return ArxivIdentifier(
            base_id=base_id,
            version=int(version_text) if version_text is not None else None,
        )

    raise NormalizationError(f"invalid arXiv identifier: {value!r}")


def normalize_arxiv_id(value: str) -> str:
    """Return a canonical, versionless arXiv identifier."""

    return parse_arxiv_id(value).base_id


def normalize_doi(value: str) -> str:
    """Return a lowercase bare DOI from accepted DOI and resolver variants."""

    text = unicodedata.normalize("NFKC", _require_string(value, kind="DOI")).strip()
    if not text:
        raise NormalizationError("DOI must not be empty")

    resolver_match = _DOI_RESOLVER_RE.match(text)
    if resolver_match is not None:
        if resolver_match.group("scheme") is None and "://" in text:
            raise NormalizationError("unsupported DOI resolver URL")
        candidate = unquote(text[resolver_match.end() :])
        if "?" in candidate or "#" in candidate:
            raise NormalizationError("DOI resolver URL must not contain a query or fragment")
    elif "://" in text:
        raise NormalizationError("DOI URL must use the doi.org resolver")
    else:
        candidate = _DOI_PREFIX_RE.sub("", text, count=1)

    candidate = candidate.casefold()
    if _DOI_RE.fullmatch(candidate) is None:
        raise NormalizationError(f"invalid DOI: {value!r}")
    return candidate


def normalize_openalex_id(value: str) -> str:
    """Return a canonical bare OpenAlex Work identifier such as ``W123``."""

    text = unicodedata.normalize("NFKC", _require_string(value, kind="OpenAlex identifier")).strip()
    if not text:
        raise NormalizationError("OpenAlex identifier must not be empty")

    parsed = urlsplit(text)
    if parsed.scheme:
        if parsed.scheme.casefold() not in {"http", "https"}:
            raise NormalizationError("OpenAlex URL must use HTTP or HTTPS")
        if parsed.hostname is None or parsed.hostname.casefold() not in {
            "openalex.org",
            "api.openalex.org",
        }:
            raise NormalizationError("OpenAlex URL must use an openalex.org host")
        if parsed.query or parsed.fragment:
            raise NormalizationError("OpenAlex URL must not contain a query or fragment")
        candidate = parsed.path.strip("/")
        if candidate.casefold().startswith("works/"):
            candidate = candidate.split("/", maxsplit=1)[1]
    else:
        candidate = text

    candidate = candidate.upper()
    if _OPENALEX_ID_RE.fullmatch(candidate) is None:
        raise NormalizationError(f"invalid OpenAlex Work identifier: {value!r}")
    return candidate


def normalize_semantic_scholar_id(value: str) -> str:
    """Return a lowercase Semantic Scholar paper SHA identifier."""

    text = unicodedata.normalize(
        "NFKC", _require_string(value, kind="Semantic Scholar identifier")
    ).strip()
    prefix = "semanticscholar:"
    if text.casefold().startswith(prefix):
        text = text[len(prefix) :]
    candidate = text.casefold()
    if _SEMANTIC_SCHOLAR_ID_RE.fullmatch(candidate) is None:
        raise NormalizationError(f"invalid Semantic Scholar paper identifier: {value!r}")
    return candidate


__all__ = [
    "ArxivIdentifier",
    "normalize_arxiv_id",
    "normalize_doi",
    "normalize_openalex_id",
    "normalize_semantic_scholar_id",
    "normalize_text",
    "normalize_title",
    "normalize_whitespace",
    "parse_arxiv_id",
    "title_fingerprint",
]
