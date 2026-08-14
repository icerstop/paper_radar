"""Conservative metadata checks used after deterministic identifier matching."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

from paper_radar.ingestion.normalize import normalize_title


@dataclass(frozen=True, slots=True)
class MetadataCompatibility:
    """Inspectable compatibility signals for one reconciliation decision."""

    title_similarity: float
    author_overlap: float | None
    publication_year_compatible: bool | None


def _author_signature(name: str) -> tuple[str, str, str]:
    normalized = normalize_title(name)
    tokens = normalized.split()
    surname = tokens[-1] if tokens else ""
    given_name = tokens[0] if len(tokens) > 1 else ""
    return normalized, surname, given_name


def _given_names_compatible(left: str, right: str) -> bool:
    """Match a full given name to itself or to an abbreviated initial.

    Matching on surname alone turns common names such as ``John Smith`` and
    ``Alice Smith`` into false positives.  A one-letter form remains useful
    for normal provider abbreviations (``Jane Doe`` versus ``J. Doe``), while
    two different unabbreviated given names are treated as contradictory.
    """

    if not left or not right:
        return False
    if left == right:
        return True
    return (len(left) == 1 or len(right) == 1) and left[0] == right[0]


def author_overlap(left: list[str], right: list[str]) -> float | None:
    """Return deterministic author coverage using full names and surnames.

    ``None`` means at least one record lacks usable author evidence. The ratio
    uses the shorter list so abbreviated provider author lists are not treated
    as contradictions solely because another provider is more complete.
    """

    left_signatures = [_author_signature(name) for name in left]
    right_signatures = [_author_signature(name) for name in right]
    left_signatures = [item for item in left_signatures if item[0]]
    right_signatures = [item for item in right_signatures if item[0]]
    if not left_signatures or not right_signatures:
        return None

    unmatched = list(right_signatures)
    matches = 0
    for full_name, surname, given_name in left_signatures:
        match_index = next(
            (
                index
                for index, (other_full, other_surname, other_given_name) in enumerate(unmatched)
                if full_name == other_full
                or (
                    len(surname) >= 3
                    and surname == other_surname
                    and _given_names_compatible(given_name, other_given_name)
                )
            ),
            None,
        )
        if match_index is not None:
            matches += 1
            unmatched.pop(match_index)

    return matches / min(len(left_signatures), len(right_signatures))


def title_similarity(left: str, right: str) -> float:
    """Return a stable similarity ratio over canonical title fingerprints."""

    return SequenceMatcher(
        None,
        normalize_title(left),
        normalize_title(right),
        autojunk=False,
    ).ratio()


def publication_year_compatible(
    left: datetime | None,
    right: datetime | None,
) -> bool | None:
    """Allow preprint/publisher dates to differ by at most one calendar year."""

    if left is None or right is None:
        return None
    return abs(left.year - right.year) <= 1


def compatibility(
    *,
    existing_title: str,
    existing_authors: list[str],
    existing_published_at: datetime | None,
    incoming_title: str,
    incoming_authors: list[str],
    incoming_published_at: datetime | None,
) -> MetadataCompatibility:
    """Calculate the metadata signals used by exact-ID and fallback checks."""

    return MetadataCompatibility(
        title_similarity=title_similarity(existing_title, incoming_title),
        author_overlap=author_overlap(existing_authors, incoming_authors),
        publication_year_compatible=publication_year_compatible(
            existing_published_at, incoming_published_at
        ),
    )


def is_severe_contradiction(signals: MetadataCompatibility) -> bool:
    """Reject extreme title conflicts, or combined title-and-author disagreement."""

    return signals.title_similarity < 0.2 or (
        signals.author_overlap is not None
        and signals.title_similarity < 0.45
        and signals.author_overlap < 0.25
    )


def is_strict_title_author_match(signals: MetadataCompatibility) -> bool:
    """Allow fallback matching only with near-identical title and compatible authors/year."""

    return (
        signals.title_similarity >= 0.97
        and signals.author_overlap is not None
        and signals.author_overlap >= 0.5
        and signals.publication_year_compatible is not False
    )


__all__ = [
    "MetadataCompatibility",
    "author_overlap",
    "compatibility",
    "is_severe_contradiction",
    "is_strict_title_author_match",
    "publication_year_compatible",
    "title_similarity",
]
