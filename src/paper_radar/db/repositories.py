"""Persistence boundaries for canonical papers, provenance, and ingestion runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import cast
from unicodedata import normalize as unicode_normalize
from uuid import UUID

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, selectinload

from paper_radar.db.models import (
    CitationObservation,
    IngestionRun,
    Paper,
    PaperAuthor,
    PaperIdentifier,
    PaperSource,
    ProviderObservation,
    ReconciliationConflict,
    SourceRunResult,
)
from paper_radar.domain.enums import (
    IdentifierNamespace,
    PaperStatus,
    PublicationStatus,
    RunStatus,
    UpsertAction,
)
from paper_radar.domain.errors import NormalizationError
from paper_radar.domain.models import EnrichmentTarget, PaperRecord, ProviderRecordRejection
from paper_radar.ingestion.normalize import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_semantic_scholar_id,
    normalize_title,
    parse_arxiv_id,
)
from paper_radar.ingestion.reconcile import (
    MetadataCompatibility,
    compatibility,
    is_severe_contradiction,
    is_strict_title_author_match,
)

RECONCILIATION_VERSION = "reconciliation_v1"


@dataclass(frozen=True, slots=True)
class UpsertResult:
    """Outcome of one deterministic persistence operation."""

    action: UpsertAction
    paper_id: int
    reconciliation_method: str = "new_paper"


class IdentityConflictError(ValueError):
    """A deterministic identity claim was ambiguous or contradicted metadata."""

    def __init__(
        self,
        message: str,
        *,
        conflict_type: str = "identity_conflict",
        incoming_identifiers: dict[str, str] | None = None,
        candidate_paper_ids: tuple[int, ...] = (),
        details: dict[str, object] | None = None,
    ) -> None:
        self.conflict_type = conflict_type
        self.incoming_identifiers = incoming_identifiers or {}
        self.candidate_paper_ids = candidate_paper_ids
        self.details = details or {}
        super().__init__(message)


def _aware_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _optional_utc(value: datetime | None, *, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _aware_utc(value, field_name=field_name)


def _earliest(current: datetime | None, incoming: datetime | None) -> datetime | None:
    if current is None:
        return incoming
    if incoming is None:
        return current
    return min(current, incoming)


def _latest(current: datetime | None, incoming: datetime | None) -> datetime | None:
    if current is None:
        return incoming
    if incoming is None:
        return current
    return max(current, incoming)


def _set_if_changed[T](instance: object, attribute: str, value: T) -> bool:
    if getattr(instance, attribute) == value:
        return False
    setattr(instance, attribute, value)
    return True


def _set_present_string(instance: object, attribute: str, value: str | None) -> bool:
    if value is None or not (cleaned := value.strip()):
        return False
    return _set_if_changed(instance, attribute, cleaned)


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    return value.strip() or None


def _normalize_strings(values: list[str]) -> list[str]:
    return sorted({value.strip() for value in values if value.strip()})


def _clean_author(name: str) -> str:
    return " ".join(unicode_normalize("NFKC", name).split())


def _normalize_author(name: str) -> str:
    return _clean_author(name).casefold()


def _json_hash(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _enum_value(value: Enum | str) -> str:
    return str(value.value if isinstance(value, Enum) else value)


_PUBLICATION_STATUS_RANK = {
    PublicationStatus.UNKNOWN: 0,
    PublicationStatus.PREPRINT: 1,
    PublicationStatus.PUBLISHED: 2,
    PublicationStatus.RETRACTED: 3,
}

_CANONICAL_NAMESPACE_ORDER = (
    IdentifierNamespace.ARXIV,
    IdentifierNamespace.DOI,
    IdentifierNamespace.OPENALEX,
    IdentifierNamespace.SEMANTIC_SCHOLAR,
    IdentifierNamespace.ACL,
    IdentifierNamespace.HF,
)

_SINGLE_VALUE_NAMESPACES = frozenset(
    {
        IdentifierNamespace.ARXIV,
        IdentifierNamespace.DOI,
        IdentifierNamespace.OPENALEX,
        IdentifierNamespace.SEMANTIC_SCHOLAR,
        IdentifierNamespace.ACL,
        IdentifierNamespace.HF,
    }
)

_GENERAL_SOURCE_PRIORITY = {
    IdentifierNamespace.ARXIV.value: 0,
    IdentifierNamespace.SEMANTIC_SCHOLAR.value: 1,
    IdentifierNamespace.OPENALEX.value: 2,
}

_VENUE_SOURCE_PRIORITY = {
    IdentifierNamespace.OPENALEX.value: 0,
    IdentifierNamespace.SEMANTIC_SCHOLAR.value: 1,
    IdentifierNamespace.ARXIV.value: 3,
}


class PaperRepository:
    """Conservatively reconcile provider records into canonical papers.

    Exact scholarly identifiers are preferred. A strict title/author/year
    fallback is used only when no identifier or source mapping resolves. Every
    accepted provider value remains available in ``provider_observations``;
    canonical fields are then recomputed with stable precedence rules.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert(
        self,
        record: PaperRecord,
        *,
        seen_at: datetime,
        source_run_result_id: int | None = None,
    ) -> UpsertResult:
        seen_at = _aware_utc(seen_at, field_name="seen_at")
        published_at = _optional_utc(record.published_at, field_name="published_at")
        updated_at = _optional_utc(record.updated_at, field_name="updated_at")
        source_name = record.source_name.strip().casefold()
        source_record_id, source_version, source_arxiv_id = self._source_identity(record)
        identifiers = self._record_identifiers(record, source_arxiv_id=source_arxiv_id)

        paper, method = self._resolve_paper(
            record,
            identifiers=identifiers,
            source_name=source_name,
            source_record_id=source_record_id,
        )
        if paper is not None:
            self._assert_metadata_compatible(paper, record, identifiers=identifiers)
            self._assert_identifier_values_compatible(paper, record, identifiers)

        if paper is None:
            canonical_key = self._canonical_key(
                record,
                identifiers=identifiers,
                source_name=source_name,
                source_record_id=source_record_id,
            )
            paper = Paper(
                canonical_key=canonical_key,
                title=record.title.strip(),
                normalized_title=normalize_title(record.title),
                abstract=_clean_optional(record.abstract),
                categories=_normalize_strings(record.categories),
                topics=_normalize_strings(record.topics),
                published_at=published_at,
                updated_at=updated_at,
                venue=_clean_optional(record.venue),
                publication_status=record.publication_status,
                status=PaperStatus.NORMALIZED,
                created_at=seen_at,
                last_seen_at=seen_at,
            )
            self._session.add(paper)
            self._session.flush()
            self._add_identifiers(paper, identifiers)
            source = self._create_source(
                paper=paper,
                source_name=source_name,
                source_record_id=source_record_id,
                source_version=source_version,
                record=record,
                published_at=published_at,
                updated_at=updated_at,
                seen_at=seen_at,
            )
            self._replace_authors(paper, record.authors)
            self._session.flush()
            self._record_provider_observation(
                paper=paper,
                source=source,
                record=record,
                seen_at=seen_at,
                source_run_result_id=source_run_result_id,
                reconciliation_method="new_paper",
            )
            self._record_citation_observation(
                paper=paper,
                source=source,
                record=record,
                seen_at=seen_at,
                source_run_result_id=source_run_result_id,
            )
            self._session.flush()
            return UpsertResult(
                action=UpsertAction.INSERTED,
                paper_id=paper.id,
                reconciliation_method="new_paper",
            )

        source, source_changed, accept_payload = self._ensure_source(
            paper=paper,
            source_name=source_name,
            source_record_id=source_record_id,
            source_version=source_version,
            record=record,
            published_at=published_at,
            updated_at=updated_at,
            seen_at=seen_at,
        )
        changed = source_changed
        if accept_payload:
            changed |= self._add_identifiers(paper, identifiers)
            changed |= self._promote_canonical_key(paper, identifiers)
            observation_added = self._record_provider_observation(
                paper=paper,
                source=source,
                record=record,
                seen_at=seen_at,
                source_run_result_id=source_run_result_id,
                reconciliation_method=method,
            )
            citation_added = self._record_citation_observation(
                paper=paper,
                source=source,
                record=record,
                seen_at=seen_at,
                source_run_result_id=source_run_result_id,
            )
            changed |= observation_added or citation_added
            # Recompute even when this payload hash already exists: observing
            # an older payload again advances its ``last_observed_at`` and can
            # legitimately mean the provider reverted a previous correction.
            changed |= self._recompute_canonical(paper)

        paper.last_seen_at = max(paper.last_seen_at, seen_at)
        if len({item.source_name for item in paper.sources}) > 1 and paper.status in {
            PaperStatus.DISCOVERED,
            PaperStatus.NORMALIZED,
        }:
            paper.status = PaperStatus.ENRICHED
            changed = True
        self._session.flush()
        return UpsertResult(
            action=UpsertAction.UPDATED if changed else UpsertAction.DEDUPLICATED,
            paper_id=paper.id,
            reconciliation_method=method,
        )

    def enrichment_targets(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> list[EnrichmentTarget]:
        """Return recent canonical records addressable by scholarly identifiers."""

        since = _aware_utc(since, field_name="since")
        until = _aware_utc(until, field_name="until")
        if since >= until:
            raise ValueError("since must be earlier than until")
        in_window = or_(
            and_(Paper.published_at >= since, Paper.published_at < until),
            and_(Paper.updated_at >= since, Paper.updated_at < until),
            and_(
                Paper.published_at.is_(None),
                Paper.updated_at.is_(None),
                Paper.last_seen_at >= since,
                Paper.last_seen_at < until,
            ),
        )
        papers = self._session.scalars(
            select(Paper)
            .where(in_window)
            .options(selectinload(Paper.identifiers), selectinload(Paper.authors))
            .order_by(Paper.id)
        ).all()
        targets: list[EnrichmentTarget] = []
        for paper in papers:
            values: dict[IdentifierNamespace, str] = {}
            for identifier in sorted(
                paper.identifiers,
                key=lambda item: (item.namespace.value, item.value),
            ):
                values.setdefault(identifier.namespace, identifier.value)
            if not any(
                namespace in values
                for namespace in (
                    IdentifierNamespace.ARXIV,
                    IdentifierNamespace.DOI,
                    IdentifierNamespace.OPENALEX,
                    IdentifierNamespace.SEMANTIC_SCHOLAR,
                )
            ):
                continue
            targets.append(
                EnrichmentTarget(
                    canonical_id=paper.canonical_key,
                    title=paper.title,
                    authors=[author.name for author in paper.authors],
                    arxiv_id=values.get(IdentifierNamespace.ARXIV),
                    doi=values.get(IdentifierNamespace.DOI),
                    openalex_id=values.get(IdentifierNamespace.OPENALEX),
                    semantic_scholar_id=values.get(IdentifierNamespace.SEMANTIC_SCHOLAR),
                )
            )
        return targets

    def _resolve_paper(
        self,
        record: PaperRecord,
        *,
        identifiers: dict[IdentifierNamespace, str],
        source_name: str,
        source_record_id: str,
    ) -> tuple[Paper | None, str]:
        matches: dict[int, Paper] = {}
        methods: list[tuple[int, str]] = []
        priority = {namespace: index for index, namespace in enumerate(_CANONICAL_NAMESPACE_ORDER)}
        for namespace, value in identifiers.items():
            paper = self._find_by_identifier(namespace, value)
            if paper is not None:
                matches[paper.id] = paper
                methods.append((priority[namespace], f"identifier:{namespace.value}"))

        source_paper = self._session.scalar(
            select(Paper)
            .join(PaperSource)
            .where(
                PaperSource.source_name == source_name,
                PaperSource.source_record_id == source_record_id,
            )
        )
        if source_paper is not None:
            matches[source_paper.id] = source_paper
            methods.append((len(priority), "source_record"))

        if record.canonical_id is not None and record.canonical_id.strip():
            canonical_paper = self._session.scalar(
                select(Paper).where(Paper.canonical_key == record.canonical_id.strip())
            )
            if canonical_paper is not None:
                matches[canonical_paper.id] = canonical_paper
                methods.append((len(priority) + 1, "enrichment_target"))

        for namespace, value in identifiers.items():
            key_paper = self._session.scalar(
                select(Paper).where(Paper.canonical_key == f"{namespace.value}:{value}")
            )
            if key_paper is not None:
                matches[key_paper.id] = key_paper

        if len(matches) > 1:
            candidate_ids = tuple(sorted(matches))
            raise IdentityConflictError(
                "incoming identifiers resolve to different canonical papers: "
                + ", ".join(str(item) for item in candidate_ids),
                conflict_type="identifier_mapping_conflict",
                incoming_identifiers=self._string_identifiers(identifiers),
                candidate_paper_ids=candidate_ids,
            )
        if matches:
            method = min(methods, default=(99, "canonical_key"))[1]
            return next(iter(matches.values())), method

        fallback_matches: list[tuple[Paper, MetadataCompatibility]] = []
        for candidate in self._session.scalars(
            select(Paper).options(selectinload(Paper.authors)).order_by(Paper.id)
        ):
            if self._has_identifier_value_conflict(candidate, identifiers):
                continue
            signals = self._compatibility(candidate, record)
            if is_strict_title_author_match(signals):
                fallback_matches.append((candidate, signals))
        if len(fallback_matches) > 1:
            candidate_ids = tuple(item.id for item, _signals in fallback_matches)
            raise IdentityConflictError(
                "strict title/author fallback is ambiguous",
                conflict_type="ambiguous_title_author_fallback",
                incoming_identifiers=self._string_identifiers(identifiers),
                candidate_paper_ids=candidate_ids,
            )
        if fallback_matches:
            return fallback_matches[0][0], "strict_title_author_year"
        return None, "new_paper"

    def _assert_metadata_compatible(
        self,
        paper: Paper,
        record: PaperRecord,
        *,
        identifiers: dict[IdentifierNamespace, str],
    ) -> None:
        signals = self._compatibility(paper, record)
        if not is_severe_contradiction(signals):
            return
        details: dict[str, object] = {
            "title_similarity": signals.title_similarity,
            "author_overlap": signals.author_overlap,
            "publication_year_compatible": signals.publication_year_compatible,
            "existing_title": paper.title,
        }
        raise IdentityConflictError(
            "identifier claim contradicts the canonical title and authors",
            conflict_type="contradictory_identifier_metadata",
            incoming_identifiers=self._string_identifiers(identifiers),
            candidate_paper_ids=(paper.id,),
            details=details,
        )

    def _assert_identifier_values_compatible(
        self,
        paper: Paper,
        record: PaperRecord,
        incoming: dict[IdentifierNamespace, str],
    ) -> None:
        conflicts = self._identifier_value_conflicts(
            paper,
            incoming,
            allow_alternate_doi=self._allows_alternate_doi(paper, record, incoming),
        )
        if conflicts:
            raise IdentityConflictError(
                "incoming record claims a different value for a canonical identifier namespace",
                conflict_type="conflicting_identifier_value",
                incoming_identifiers=self._string_identifiers(incoming),
                candidate_paper_ids=(paper.id,),
                details={"namespace_conflicts": conflicts},
            )

    @classmethod
    def _has_identifier_value_conflict(
        cls,
        paper: Paper,
        incoming: dict[IdentifierNamespace, str],
    ) -> bool:
        return bool(cls._identifier_value_conflicts(paper, incoming))

    @staticmethod
    def _identifier_value_conflicts(
        paper: Paper,
        incoming: dict[IdentifierNamespace, str],
        *,
        allow_alternate_doi: bool = False,
    ) -> dict[str, object]:
        existing: dict[IdentifierNamespace, set[str]] = {}
        for identifier in paper.identifiers:
            existing.setdefault(identifier.namespace, set()).add(identifier.value)
        return {
            namespace.value: {"existing": sorted(existing[namespace]), "incoming": value}
            for namespace, value in incoming.items()
            if namespace in _SINGLE_VALUE_NAMESPACES
            and not (namespace is IdentifierNamespace.DOI and allow_alternate_doi)
            and namespace in existing
            and value not in existing[namespace]
        }

    @classmethod
    def _allows_alternate_doi(
        cls,
        paper: Paper,
        record: PaperRecord,
        incoming: dict[IdentifierNamespace, str],
    ) -> bool:
        """Allow preprint/publisher DOI variants only behind a shared arXiv ID.

        DOI-only disagreement remains a hard conflict.  OpenAlex documents the
        uncommon case where one scholarly work carries both preprint and
        published DOIs, so an exact arXiv mapping plus compatible title/author
        evidence is strong enough to retain both DOI claims on one paper.
        """

        incoming_arxiv = incoming.get(IdentifierNamespace.ARXIV)
        incoming_doi = incoming.get(IdentifierNamespace.DOI)
        if incoming_arxiv is None or incoming_doi is None:
            return False
        existing_arxiv = {
            identifier.value
            for identifier in paper.identifiers
            if identifier.namespace is IdentifierNamespace.ARXIV
        }
        if incoming_arxiv not in existing_arxiv:
            return False
        signals = cls._compatibility(paper, record)
        return signals.title_similarity >= 0.8 and (
            signals.author_overlap is None or signals.author_overlap >= 0.5
        )

    @staticmethod
    def _compatibility(paper: Paper, record: PaperRecord) -> MetadataCompatibility:
        return compatibility(
            existing_title=paper.title,
            existing_authors=[author.name for author in paper.authors],
            existing_published_at=paper.published_at,
            incoming_title=record.title,
            incoming_authors=record.authors,
            incoming_published_at=record.published_at,
        )

    def _find_by_identifier(
        self,
        namespace: IdentifierNamespace,
        value: str,
    ) -> Paper | None:
        return self._session.scalar(
            select(Paper)
            .join(PaperIdentifier)
            .where(
                PaperIdentifier.namespace == namespace,
                PaperIdentifier.value == value,
            )
        )

    def _record_identifiers(
        self,
        record: PaperRecord,
        *,
        source_arxiv_id: str | None,
    ) -> dict[IdentifierNamespace, str]:
        identifiers: dict[IdentifierNamespace, str] = {}

        def add(namespace: IdentifierNamespace, raw: str | None) -> None:
            if raw is None or not raw.strip():
                return
            try:
                value = self._normalize_identifier(namespace, raw)
            except NormalizationError as exc:
                raise IdentityConflictError(
                    str(exc),
                    conflict_type="invalid_identifier",
                    incoming_identifiers={namespace.value: raw},
                ) from exc
            previous = identifiers.get(namespace)
            if previous is not None and previous != value:
                raise IdentityConflictError(
                    f"record contains contradictory {namespace.value} identifiers",
                    conflict_type="record_identifier_conflict",
                    incoming_identifiers={namespace.value: f"{previous} | {value}"},
                )
            identifiers[namespace] = value

        add(IdentifierNamespace.ARXIV, record.arxiv_id or source_arxiv_id)
        add(IdentifierNamespace.DOI, record.doi)
        record_source_name = record.source_name.strip().casefold()
        add(
            IdentifierNamespace.SEMANTIC_SCHOLAR,
            record.semantic_scholar_id
            or (
                record.source_record_id
                if record_source_name == IdentifierNamespace.SEMANTIC_SCHOLAR.value
                else None
            ),
        )
        add(
            IdentifierNamespace.OPENALEX,
            record.openalex_id
            or (
                record.source_record_id
                if record_source_name == IdentifierNamespace.OPENALEX.value
                else None
            ),
        )
        add(IdentifierNamespace.ACL, record.acl_id)
        if record.source_name.strip().casefold() == IdentifierNamespace.HF.value:
            add(IdentifierNamespace.HF, record.source_record_id)

        external_key_map = {
            "arxiv": IdentifierNamespace.ARXIV,
            "arxivid": IdentifierNamespace.ARXIV,
            "arxiv_id": IdentifierNamespace.ARXIV,
            "doi": IdentifierNamespace.DOI,
            "openalex": IdentifierNamespace.OPENALEX,
            "openalexid": IdentifierNamespace.OPENALEX,
            "openalex_id": IdentifierNamespace.OPENALEX,
            "semanticscholar": IdentifierNamespace.SEMANTIC_SCHOLAR,
            "semantic_scholar": IdentifierNamespace.SEMANTIC_SCHOLAR,
            "s2paperid": IdentifierNamespace.SEMANTIC_SCHOLAR,
            "acl": IdentifierNamespace.ACL,
            "acl_id": IdentifierNamespace.ACL,
        }
        for key, value in sorted(record.external_ids.items()):
            normalized_key = key.strip().casefold().replace("-", "_")
            namespace = external_key_map.get(normalized_key)
            if namespace is not None:
                add(namespace, value)
        return identifiers

    @staticmethod
    def _normalize_identifier(namespace: IdentifierNamespace, value: str) -> str:
        if namespace is IdentifierNamespace.ARXIV:
            return normalize_arxiv_id(value)
        if namespace is IdentifierNamespace.DOI:
            return normalize_doi(value)
        if namespace is IdentifierNamespace.OPENALEX:
            return normalize_openalex_id(value)
        if namespace is IdentifierNamespace.SEMANTIC_SCHOLAR:
            return normalize_semantic_scholar_id(value)
        return value.strip()

    def _source_identity(self, record: PaperRecord) -> tuple[str, int | None, str | None]:
        source_name = record.source_name.strip().casefold()
        source_record_id = record.source_record_id.strip()
        if source_name == IdentifierNamespace.OPENALEX.value:
            try:
                normalized_source_id = normalize_openalex_id(source_record_id)
                normalized_record_id = (
                    normalize_openalex_id(record.openalex_id)
                    if record.openalex_id is not None
                    else normalized_source_id
                )
            except NormalizationError as exc:
                raise IdentityConflictError(
                    str(exc),
                    conflict_type="invalid_identifier",
                    incoming_identifiers={"openalex": record.openalex_id or source_record_id},
                ) from exc
            if normalized_source_id != normalized_record_id:
                raise IdentityConflictError(
                    "OpenAlex source_record_id and openalex_id disagree",
                    conflict_type="record_identifier_conflict",
                    incoming_identifiers={
                        "openalex": f"{normalized_source_id} | {normalized_record_id}"
                    },
                )
            return normalized_source_id, None, None
        if source_name == IdentifierNamespace.SEMANTIC_SCHOLAR.value:
            try:
                normalized_source_id = normalize_semantic_scholar_id(source_record_id)
                normalized_record_id = (
                    normalize_semantic_scholar_id(record.semantic_scholar_id)
                    if record.semantic_scholar_id is not None
                    else normalized_source_id
                )
            except NormalizationError as exc:
                raise IdentityConflictError(
                    str(exc),
                    conflict_type="invalid_identifier",
                    incoming_identifiers={
                        "semantic_scholar": record.semantic_scholar_id or source_record_id
                    },
                ) from exc
            if normalized_source_id != normalized_record_id:
                raise IdentityConflictError(
                    "Semantic Scholar source_record_id and semantic_scholar_id disagree",
                    conflict_type="record_identifier_conflict",
                    incoming_identifiers={
                        "semantic_scholar": f"{normalized_source_id} | {normalized_record_id}"
                    },
                )
            return normalized_source_id, None, None
        if source_name != IdentifierNamespace.ARXIV.value:
            return source_record_id, None, None

        parsed = parse_arxiv_id(source_record_id)
        if (
            record.arxiv_version is not None
            and parsed.version is not None
            and record.arxiv_version != parsed.version
        ):
            raise IdentityConflictError(
                "arxiv_version and source_record_id contain different versions: "
                f"v{record.arxiv_version} != v{parsed.version}",
                conflict_type="record_identifier_conflict",
            )
        version = record.arxiv_version if record.arxiv_version is not None else parsed.version
        if record.arxiv_id is not None:
            explicit = normalize_arxiv_id(record.arxiv_id)
            if explicit != parsed.base_id:
                raise IdentityConflictError(
                    "arxiv_id and source_record_id identify different works: "
                    f"{explicit!r} != {parsed.base_id!r}",
                    conflict_type="record_identifier_conflict",
                )
        versioned_id = f"{parsed.base_id}v{version}" if version is not None else parsed.base_id
        return versioned_id, version, parsed.base_id

    @staticmethod
    def _canonical_key(
        record: PaperRecord,
        *,
        identifiers: dict[IdentifierNamespace, str],
        source_name: str,
        source_record_id: str,
    ) -> str:
        for namespace in _CANONICAL_NAMESPACE_ORDER:
            if value := identifiers.get(namespace):
                return f"{namespace.value}:{value}"
        if record.canonical_id is not None and record.canonical_id.strip():
            return record.canonical_id.strip()
        return f"source:{source_name}:{source_record_id}"

    def _add_identifiers(
        self,
        paper: Paper,
        identifiers: dict[IdentifierNamespace, str],
    ) -> bool:
        changed = False
        for namespace in _CANONICAL_NAMESPACE_ORDER:
            value = identifiers.get(namespace)
            if value is None:
                continue
            existing = self._session.scalar(
                select(PaperIdentifier).where(
                    PaperIdentifier.namespace == namespace,
                    PaperIdentifier.value == value,
                )
            )
            if existing is None:
                paper.identifiers.append(PaperIdentifier(namespace=namespace, value=value))
                changed = True
            elif existing.paper_id != paper.id:
                raise IdentityConflictError(
                    f"{namespace.value}:{value} is already mapped to paper {existing.paper_id}",
                    conflict_type="identifier_mapping_conflict",
                    incoming_identifiers={namespace.value: value},
                    candidate_paper_ids=(paper.id, existing.paper_id),
                )
        return changed

    @staticmethod
    def _promote_canonical_key(
        paper: Paper,
        identifiers: dict[IdentifierNamespace, str],
    ) -> bool:
        preferred: str | None = None
        preferred_rank = len(_CANONICAL_NAMESPACE_ORDER)
        for rank, namespace in enumerate(_CANONICAL_NAMESPACE_ORDER):
            if value := identifiers.get(namespace):
                preferred = f"{namespace.value}:{value}"
                preferred_rank = rank
                break
        if preferred is None:
            return False
        current_prefix = paper.canonical_key.partition(":")[0]
        current_rank = next(
            (
                index
                for index, namespace in enumerate(_CANONICAL_NAMESPACE_ORDER)
                if namespace.value == current_prefix
            ),
            len(_CANONICAL_NAMESPACE_ORDER),
        )
        if preferred_rank >= current_rank:
            return False
        return _set_if_changed(paper, "canonical_key", preferred)

    def _create_source(
        self,
        *,
        paper: Paper,
        source_name: str,
        source_record_id: str,
        source_version: int | None,
        record: PaperRecord,
        published_at: datetime | None,
        updated_at: datetime | None,
        seen_at: datetime,
    ) -> PaperSource:
        owner = self._session.scalar(
            select(PaperSource.paper_id).where(
                PaperSource.source_name == source_name,
                PaperSource.source_record_id == source_record_id,
            )
        )
        if owner is not None and owner != paper.id:
            raise IdentityConflictError(
                f"source record {source_name}:{source_record_id} is already mapped to paper {owner}",
                conflict_type="source_record_conflict",
                candidate_paper_ids=(paper.id, owner),
            )
        source = PaperSource(
            paper_id=paper.id,
            source_name=source_name,
            source_record_id=source_record_id,
            source_version=source_version,
            source_url=_clean_optional(record.source_url),
            pdf_url=_clean_optional(record.pdf_url),
            published_at=published_at,
            updated_at=updated_at,
            first_seen_at=seen_at,
            last_seen_at=seen_at,
        )
        self._session.add(source)
        self._session.flush()
        return source

    def _ensure_source(
        self,
        *,
        paper: Paper,
        source_name: str,
        source_record_id: str,
        source_version: int | None,
        record: PaperRecord,
        published_at: datetime | None,
        updated_at: datetime | None,
        seen_at: datetime,
    ) -> tuple[PaperSource, bool, bool]:
        source = self._session.scalar(
            select(PaperSource).where(
                PaperSource.source_name == source_name,
                PaperSource.source_record_id == source_record_id,
            )
        )
        if source is not None and source.paper_id != paper.id:
            raise IdentityConflictError(
                f"source record {source_name}:{source_record_id} maps to paper {source.paper_id}",
                conflict_type="source_record_conflict",
                candidate_paper_ids=(paper.id, source.paper_id),
            )
        if source is None and source_name == IdentifierNamespace.ARXIV.value:
            source = self._session.scalar(
                select(PaperSource).where(
                    PaperSource.paper_id == paper.id,
                    PaperSource.source_name == source_name,
                )
            )
        if source is None:
            return (
                self._create_source(
                    paper=paper,
                    source_name=source_name,
                    source_record_id=source_record_id,
                    source_version=source_version,
                    record=record,
                    published_at=published_at,
                    updated_at=updated_at,
                    seen_at=seen_at,
                ),
                True,
                True,
            )

        accept_payload = self._accept_source_observation(
            current_version=source.source_version,
            incoming_version=source_version,
            current_updated_at=source.updated_at,
            incoming_updated_at=updated_at,
            source_name=source_name,
        )
        source.last_seen_at = max(source.last_seen_at, seen_at)
        changed = False
        if accept_payload:
            changed |= _set_if_changed(
                source,
                "published_at",
                _earliest(source.published_at, published_at),
            )
            changed |= _set_if_changed(
                source,
                "updated_at",
                _latest(source.updated_at, updated_at),
            )
            changed |= _set_present_string(source, "source_url", record.source_url)
            changed |= _set_present_string(source, "pdf_url", record.pdf_url)
            if source_name == IdentifierNamespace.ARXIV.value:
                if source_version is not None and (
                    source.source_version is None or source_version >= source.source_version
                ):
                    changed |= _set_if_changed(source, "source_record_id", source_record_id)
                    changed |= _set_if_changed(source, "source_version", source_version)
            else:
                changed |= _set_if_changed(source, "source_record_id", source_record_id)
        return source, changed, accept_payload

    @staticmethod
    def _accept_source_observation(
        *,
        current_version: int | None,
        incoming_version: int | None,
        current_updated_at: datetime | None,
        incoming_updated_at: datetime | None,
        source_name: str,
    ) -> bool:
        if source_name != IdentifierNamespace.ARXIV.value:
            return True
        if current_version is not None and incoming_version is not None:
            return incoming_version >= current_version
        if current_updated_at is None:
            return True
        if incoming_updated_at is None:
            return False
        return incoming_updated_at >= current_updated_at

    def _record_provider_observation(
        self,
        *,
        paper: Paper,
        source: PaperSource,
        record: PaperRecord,
        seen_at: datetime,
        source_run_result_id: int | None,
        reconciliation_method: str,
    ) -> bool:
        payload = cast(
            dict[str, object],
            record.model_dump(
                mode="json",
                exclude={
                    "canonical_id",
                    "citation_count",
                    "influential_citation_count",
                    "reference_count",
                },
            ),
        )
        payload_hash = _json_hash(payload)
        existing = self._session.scalar(
            select(ProviderObservation).where(
                ProviderObservation.paper_source_id == source.id,
                ProviderObservation.payload_hash == payload_hash,
            )
        )
        if existing is not None:
            existing.last_observed_at = max(existing.last_observed_at, seen_at)
            return False

        source_metadata = cast(dict[str, object], record.model_dump(mode="json")["source_metadata"])
        source_metadata = dict(source_metadata)
        if record.code_urls:
            source_metadata["code_urls"] = list(record.code_urls)
        if record.data_urls:
            source_metadata["data_urls"] = list(record.data_urls)
        open_access_metadata: dict[str, object] = {}
        if record.is_open_access is not None:
            open_access_metadata["is_open_access"] = record.is_open_access
        if record.open_access_status is not None:
            open_access_metadata["status"] = record.open_access_status
        fulltext_metadata: dict[str, object] = {}
        if record.full_text_available is not None:
            fulltext_metadata["available"] = record.full_text_available
        retraction_metadata: dict[str, object] = {}
        if record.is_retracted is not None:
            retraction_metadata["is_retracted"] = record.is_retracted

        self._session.add(
            ProviderObservation(
                paper_id=paper.id,
                paper_source_id=source.id,
                source_run_result_id=source_run_result_id,
                payload_hash=payload_hash,
                title=record.title.strip(),
                normalized_title=normalize_title(record.title),
                abstract=_clean_optional(record.abstract),
                authors=[_clean_author(name) for name in record.authors if _clean_author(name)],
                categories=_normalize_strings(record.categories),
                topics=_normalize_strings(record.topics),
                published_at=record.published_at,
                updated_at=record.updated_at,
                provider_updated_at=record.provider_updated_at,
                venue=_clean_optional(record.venue),
                doi=_clean_optional(record.doi),
                publication_status=record.publication_status,
                external_ids=dict(sorted(record.external_ids.items())),
                source_url=_clean_optional(record.source_url),
                pdf_url=_clean_optional(record.pdf_url),
                work_type=_clean_optional(record.work_type),
                language=_clean_optional(record.language),
                open_access_metadata=open_access_metadata,
                fulltext_metadata=fulltext_metadata,
                retraction_metadata=retraction_metadata,
                source_metadata=source_metadata,
                reconciliation_method=reconciliation_method,
                reconciliation_version=RECONCILIATION_VERSION,
                first_observed_at=seen_at,
                last_observed_at=seen_at,
            )
        )
        self._session.flush()
        return True

    def _record_citation_observation(
        self,
        *,
        paper: Paper,
        source: PaperSource,
        record: PaperRecord,
        seen_at: datetime,
        source_run_result_id: int | None,
    ) -> bool:
        if (
            record.citation_count is None
            and record.influential_citation_count is None
            and record.reference_count is None
        ):
            return False
        payload = {
            "citation_count": record.citation_count,
            "influential_citation_count": record.influential_citation_count,
            "reference_count": record.reference_count,
        }
        payload_hash = _json_hash(payload)
        existing = self._session.scalar(
            select(CitationObservation).where(
                CitationObservation.paper_source_id == source.id,
                CitationObservation.payload_hash == payload_hash,
            )
        )
        if existing is not None:
            # Keep the most recent time at which this unchanged provider count
            # was actually observed without creating duplicate snapshots.
            if seen_at >= existing.observed_at:
                existing.observed_at = seen_at
                existing.source_run_result_id = source_run_result_id
            return False
        self._session.add(
            CitationObservation(
                paper_id=paper.id,
                paper_source_id=source.id,
                source_run_result_id=source_run_result_id,
                citation_count=record.citation_count,
                influential_citation_count=record.influential_citation_count,
                reference_count=record.reference_count,
                payload_hash=payload_hash,
                observed_at=seen_at,
            )
        )
        return True

    def _recompute_canonical(self, paper: Paper) -> bool:
        rows = self._session.execute(
            select(ProviderObservation, PaperSource)
            .join(PaperSource, ProviderObservation.paper_source_id == PaperSource.id)
            .where(ProviderObservation.paper_id == paper.id)
        ).all()
        observations = [(row[0], row[1]) for row in rows]
        if not observations:
            return False
        general = self._rank_observations(observations, priorities=_GENERAL_SOURCE_PRIORITY)
        venues = self._rank_observations(observations, priorities=_VENUE_SOURCE_PRIORITY)
        changed = False

        title = self._first_text(general, "title")
        if title is not None:
            changed |= _set_if_changed(paper, "title", title)
            changed |= _set_if_changed(paper, "normalized_title", normalize_title(title))
        abstract = self._first_text(general, "abstract")
        if abstract is not None:
            changed |= _set_if_changed(paper, "abstract", abstract)
        venue = self._first_text(venues, "venue")
        if venue is not None:
            changed |= _set_if_changed(paper, "venue", venue)

        authors = self._first_list(general, "authors")
        if authors:
            changed |= self._replace_authors(paper, authors)
        categories = self._first_list(general, "categories")
        if categories:
            changed |= _set_if_changed(paper, "categories", _normalize_strings(categories))

        latest_by_source = self._latest_observations_by_source(observations)
        topics = sorted(
            {
                topic.strip()
                for observation in latest_by_source.values()
                for topic in observation.topics
                if topic.strip()
            }
        )
        changed |= _set_if_changed(paper, "topics", topics)

        published_values = [
            observation.published_at
            for observation in latest_by_source.values()
            if observation.published_at is not None
        ]
        if published_values:
            changed |= _set_if_changed(paper, "published_at", min(published_values))
        arxiv_updates = [
            observation.updated_at
            for observation, source in observations
            if latest_by_source[source.id].id == observation.id
            if source.source_name == IdentifierNamespace.ARXIV.value
            and observation.updated_at is not None
        ]
        other_updates = [
            observation.updated_at
            for observation in latest_by_source.values()
            if observation.updated_at is not None
        ]
        updates = arxiv_updates or other_updates
        if updates:
            changed |= _set_if_changed(paper, "updated_at", max(updates))

        strongest_status = max(
            (observation.publication_status for observation in latest_by_source.values()),
            key=_PUBLICATION_STATUS_RANK.__getitem__,
        )
        changed |= _set_if_changed(paper, "publication_status", strongest_status)
        return changed

    @staticmethod
    def _rank_observations(
        observations: list[tuple[ProviderObservation, PaperSource]],
        *,
        priorities: dict[str, int],
    ) -> list[tuple[ProviderObservation, PaperSource]]:
        fallback_priority = max(priorities.values(), default=-1) + 1

        def key(item: tuple[ProviderObservation, PaperSource]) -> tuple[object, ...]:
            observation, source = item
            if source.source_name == IdentifierNamespace.ARXIV.value:
                freshness = observation.updated_at or observation.last_observed_at
            else:
                freshness = observation.provider_updated_at or observation.last_observed_at
            return (
                priorities.get(source.source_name, fallback_priority),
                -freshness.timestamp(),
                -observation.last_observed_at.timestamp(),
                source.source_name,
                source.source_record_id,
                observation.payload_hash,
            )

        return sorted(observations, key=key)

    @classmethod
    def _latest_observations_by_source(
        cls,
        observations: list[tuple[ProviderObservation, PaperSource]],
    ) -> dict[int, ProviderObservation]:
        latest: dict[int, ProviderObservation] = {}
        for observation, source in cls._rank_observations(observations, priorities={}):
            latest.setdefault(source.id, observation)
        return latest

    @staticmethod
    def _first_text(
        observations: list[tuple[ProviderObservation, PaperSource]],
        attribute: str,
    ) -> str | None:
        for observation, _source in observations:
            value = cast(str | None, getattr(observation, attribute))
            if value is not None and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _first_list(
        observations: list[tuple[ProviderObservation, PaperSource]],
        attribute: str,
    ) -> list[str]:
        for observation, _source in observations:
            values = cast(list[str], getattr(observation, attribute))
            if values:
                return values
        return []

    @staticmethod
    def _replace_authors(paper: Paper, names: list[str]) -> bool:
        cleaned_names = [_clean_author(name) for name in names if _clean_author(name)]
        ordered = sorted(paper.authors, key=lambda item: item.position)
        if [author.name for author in ordered] == cleaned_names:
            return False
        for position, name in enumerate(cleaned_names):
            if position < len(ordered):
                author = ordered[position]
                author.position = position
                author.name = name
                author.normalized_name = _normalize_author(name)
            else:
                paper.authors.append(
                    PaperAuthor(
                        position=position,
                        name=name,
                        normalized_name=_normalize_author(name),
                    )
                )
        for author in ordered[len(cleaned_names) :]:
            paper.authors.remove(author)
        return True

    @staticmethod
    def _string_identifiers(
        identifiers: dict[IdentifierNamespace, str],
    ) -> dict[str, str]:
        return {namespace.value: value for namespace, value in sorted(identifiers.items())}


class ConflictRepository:
    """Durably retain and occurrence-count rejected reconciliation claims."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def record(
        self,
        *,
        record: PaperRecord,
        error: IdentityConflictError,
        seen_at: datetime,
        source_run_result_id: int | None = None,
        fingerprint_context: dict[str, object] | None = None,
    ) -> int:
        seen_at = _aware_utc(seen_at, field_name="seen_at")
        source_name = record.source_name.strip().casefold()
        source_record_id = record.source_record_id.strip()
        identifiers = dict(error.incoming_identifiers)
        for key, value in {
            "arxiv": record.arxiv_id,
            "doi": record.doi,
            "openalex": record.openalex_id,
            "semantic_scholar": record.semantic_scholar_id,
        }.items():
            if value is not None:
                identifiers.setdefault(key, value)
        fingerprint_payload: dict[str, object] = {
            "candidate_paper_ids": error.candidate_paper_ids,
            "conflict_type": error.conflict_type,
            "incoming_identifiers": identifiers,
            "source_name": source_name,
            "source_record_id": source_record_id,
        }
        if fingerprint_context:
            fingerprint_payload["context"] = fingerprint_context
        fingerprint = _json_hash(fingerprint_payload)
        existing = self._session.scalar(
            select(ReconciliationConflict).where(ReconciliationConflict.fingerprint == fingerprint)
        )
        if existing is not None:
            existing.last_seen_at = max(existing.last_seen_at, seen_at)
            existing.occurrence_count += 1
            if source_run_result_id is not None:
                existing.source_run_result_id = source_run_result_id
            self._session.flush()
            return existing.id
        conflict = ReconciliationConflict(
            source_run_result_id=source_run_result_id,
            source_name=source_name,
            source_record_id=source_record_id,
            conflict_type=error.conflict_type,
            fingerprint=fingerprint,
            incoming_identifiers=identifiers,
            incoming_title=record.title,
            incoming_authors=list(record.authors),
            candidate_paper_ids=list(error.candidate_paper_ids),
            details={"message": str(error), **error.details},
            status="OPEN",
            first_seen_at=seen_at,
            last_seen_at=seen_at,
            occurrence_count=1,
        )
        self._session.add(conflict)
        self._session.flush()
        return conflict.id

    def record_provider_rejection(
        self,
        *,
        rejection: ProviderRecordRejection,
        seen_at: datetime,
        source_run_result_id: int | None = None,
    ) -> int:
        """Persist an adapter-level rejection using the normal conflict ledger."""

        candidate_paper_ids: set[int] = set()
        target_paper_id = self._session.scalar(
            select(Paper.id).where(Paper.canonical_key == rejection.target_canonical_id)
        )
        if target_paper_id is not None:
            candidate_paper_ids.add(target_paper_id)
        for raw_namespace, value in rejection.incoming_identifiers.items():
            try:
                namespace = IdentifierNamespace(raw_namespace)
            except ValueError:
                continue
            owner_ids = self._session.scalars(
                select(PaperIdentifier.paper_id).where(
                    PaperIdentifier.namespace == namespace,
                    PaperIdentifier.value == value,
                )
            )
            candidate_paper_ids.update(owner_ids)
        error = IdentityConflictError(
            rejection.message,
            conflict_type=rejection.conflict_type,
            incoming_identifiers=rejection.incoming_identifiers,
            candidate_paper_ids=tuple(sorted(candidate_paper_ids)),
            details={
                **rejection.details,
                "requested_lookup": rejection.requested_lookup,
                "target_canonical_id": rejection.target_canonical_id,
            },
        )
        return self.record(
            record=rejection.record,
            error=error,
            seen_at=seen_at,
            source_run_result_id=source_run_result_id,
            fingerprint_context={
                "requested_lookup": rejection.requested_lookup,
                "target_canonical_id": rejection.target_canonical_id,
            },
        )


class IngestionRunRepository:
    """Small persistence API for aggregate and provider ingestion diagnostics."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def start(
        self,
        *,
        run_id: UUID,
        since: datetime,
        until: datetime,
        started_at: datetime,
    ) -> None:
        self._session.add(
            IngestionRun(
                id=str(run_id),
                since_at=_aware_utc(since, field_name="since"),
                until_at=_aware_utc(until, field_name="until"),
                started_at=_aware_utc(started_at, field_name="started_at"),
                status="RUNNING",
                inserted_count=0,
                updated_count=0,
                deduplicated_count=0,
                rejected_count=0,
                conflict_count=0,
            )
        )

    def start_source(self, *, run_id: UUID, source_name: str, started_at: datetime) -> int:
        result = SourceRunResult(
            ingestion_run_id=str(run_id),
            source_name=source_name.strip().casefold(),
            started_at=_aware_utc(started_at, field_name="started_at"),
            status="RUNNING",
            fetched_count=0,
            inserted_count=0,
            updated_count=0,
            deduplicated_count=0,
            rejected_count=0,
            conflict_count=0,
            retry_count=0,
            diagnostics={},
        )
        self._session.add(result)
        self._session.flush()
        return result.id

    def finish_source(
        self,
        *,
        source_result_id: int,
        completed_at: datetime,
        status: str,
        fetched: int,
        inserted: int,
        updated: int,
        deduplicated: int,
        rejected: int,
        conflicts: int,
        retry_count: int,
        error: Exception | None,
        diagnostics: dict[str, object] | None = None,
    ) -> None:
        result = self._session.get(SourceRunResult, source_result_id)
        if result is None:
            raise LookupError(f"unknown source run result: {source_result_id}")
        result.completed_at = _aware_utc(completed_at, field_name="completed_at")
        result.status = status
        result.fetched_count = fetched
        result.inserted_count = inserted
        result.updated_count = updated
        result.deduplicated_count = deduplicated
        result.rejected_count = rejected
        result.conflict_count = conflicts
        result.retry_count = max(0, retry_count)
        result.diagnostics = diagnostics or {}
        if error is not None:
            result.error_type = type(error).__name__
            result.error_message = str(error)
            http_status = getattr(error, "status_code", None)
            if isinstance(http_status, int):
                result.http_status = http_status
            retry_after = getattr(error, "retry_after", None)
            if isinstance(retry_after, int | float):
                result.retry_after_seconds = float(retry_after)

    def finish(
        self,
        *,
        run_id: UUID,
        completed_at: datetime,
        status: RunStatus,
        inserted: int,
        updated: int,
        deduplicated: int,
        rejected: int,
        conflicts: int,
    ) -> None:
        run = self._session.get(IngestionRun, str(run_id))
        if run is None:
            raise LookupError(f"unknown ingestion run: {run_id}")
        run.completed_at = _aware_utc(completed_at, field_name="completed_at")
        run.status = status.value
        run.inserted_count = inserted
        run.updated_count = updated
        run.deduplicated_count = deduplicated
        run.rejected_count = rejected
        run.conflict_count = conflicts


__all__ = [
    "RECONCILIATION_VERSION",
    "ConflictRepository",
    "IdentityConflictError",
    "IngestionRunRepository",
    "PaperRepository",
    "UpsertResult",
]
