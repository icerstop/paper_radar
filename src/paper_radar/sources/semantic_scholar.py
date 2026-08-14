"""Semantic Scholar Graph API batch-enrichment adapter."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, date, datetime
from itertools import batched
from typing import cast

import httpx

from paper_radar.domain.enums import PublicationStatus
from paper_radar.domain.errors import NormalizationError, SourceParseError, SourceRequestError
from paper_radar.domain.models import (
    EnrichmentTarget,
    JsonValue,
    PaperRecord,
    ProviderRecordRejection,
)
from paper_radar.ingestion.normalize import (
    normalize_doi,
    normalize_semantic_scholar_id,
    normalize_whitespace,
    parse_arxiv_id,
)
from paper_radar.sources.http import RequestPacer, ResilientHttpClient, Sleep

logger = logging.getLogger(__name__)

DEFAULT_SEMANTIC_SCHOLAR_API_URL = "https://api.semanticscholar.org/graph/v1"
MAX_BATCH_SIZE = 500
NO_VALID_PAPER_IDS_ERROR = "No valid paper ids given"

# Deliberately exclude embeddings, TLDRs, and nested citation/reference
# payloads.  The aggregate fields below are sufficient for provenance and
# reconciliation, and keep batch responses bounded.
SEMANTIC_SCHOLAR_FIELDS = (
    "paperId",
    "externalIds",
    "url",
    "title",
    "abstract",
    "authors",
    "publicationDate",
    "year",
    "venue",
    "publicationTypes",
    "citationCount",
    "influentialCitationCount",
    "referenceCount",
    "isOpenAccess",
    "openAccessPdf",
    "fieldsOfStudy",
    "s2FieldsOfStudy",
)


def _mapping(value: object, *, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise SourceParseError(
            f"Semantic Scholar field {field_name!r} must be an object",
            source="semantic_scholar",
        )
    return cast(dict[str, object], value)


def _optional_mapping(value: object, *, field_name: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    return _mapping(value, field_name=field_name)


def _list(value: object, *, field_name: str) -> list[object]:
    if not isinstance(value, list):
        raise SourceParseError(
            f"Semantic Scholar field {field_name!r} must be an array",
            source="semantic_scholar",
        )
    return cast(list[object], value)


def _optional_string(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SourceParseError(
            f"Semantic Scholar field {field_name!r} must be a string or null",
            source="semantic_scholar",
        )
    normalized = normalize_whitespace(value)
    return normalized or None


def _optional_bool(value: object, *, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise SourceParseError(
            f"Semantic Scholar field {field_name!r} must be a boolean or null",
            source="semantic_scholar",
        )
    return value


def _optional_count(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SourceParseError(
            f"Semantic Scholar field {field_name!r} must be a non-negative integer or null",
            source="semantic_scholar",
        )
    return value


def _parse_date(value: object) -> datetime | None:
    text = _optional_string(value, field_name="publicationDate")
    if text is None:
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise SourceParseError(
            f"invalid Semantic Scholar publicationDate: {text!r}",
            source="semantic_scholar",
        ) from exc
    return datetime(parsed.year, parsed.month, parsed.day, tzinfo=UTC)


def _external_id_items(value: object) -> dict[str, str]:
    external = _optional_mapping(value, field_name="externalIds")
    if external is None:
        return {}
    result: dict[str, str] = {}
    for raw_namespace, raw_value in external.items():
        if raw_value is None:
            continue
        if not isinstance(raw_value, (str, int)) or isinstance(raw_value, bool):
            raise SourceParseError(
                f"Semantic Scholar external ID {raw_namespace!r} must be text or an integer",
                source="semantic_scholar",
            )
        result[raw_namespace.casefold()] = str(raw_value)
    return result


def _normalized_external_ids(
    paper_id: str, raw_external: Mapping[str, str]
) -> tuple[dict[str, str], str | None, str | None, int | None, str | None]:
    external_ids = {"semantic_scholar": paper_id}
    doi: str | None = None
    arxiv_id: str | None = None
    arxiv_version: int | None = None
    acl_id: str | None = None

    raw_doi = raw_external.get("doi")
    if raw_doi is not None:
        try:
            doi = normalize_doi(raw_doi)
        except NormalizationError:
            logger.warning("Ignoring malformed optional Semantic Scholar DOI")
        else:
            external_ids["doi"] = doi

    raw_arxiv = raw_external.get("arxiv")
    if raw_arxiv is not None:
        try:
            parsed_arxiv = parse_arxiv_id(raw_arxiv)
        except NormalizationError:
            logger.warning("Ignoring malformed optional Semantic Scholar arXiv ID")
        else:
            arxiv_id = parsed_arxiv.base_id
            arxiv_version = parsed_arxiv.version
            external_ids["arxiv"] = arxiv_id

    raw_acl = raw_external.get("acl")
    if raw_acl is not None and raw_acl.strip():
        acl_id = raw_acl.strip()
        external_ids["acl"] = acl_id

    namespace_names = {
        "corpusid": "corpus_id",
        "mag": "mag",
        "pubmed": "pmid",
        "pubmedcentral": "pmcid",
    }
    for raw_namespace, normalized_namespace in namespace_names.items():
        identifier = raw_external.get(raw_namespace)
        if identifier is not None and identifier.strip():
            external_ids[normalized_namespace] = identifier.strip()

    return external_ids, doi, arxiv_id, arxiv_version, acl_id


def _parse_authors(value: object) -> list[str]:
    if value is None:
        return []
    authors: list[str] = []
    for item in _list(value, field_name="authors"):
        author = _mapping(item, field_name="authors[]")
        name = _optional_string(author.get("name"), field_name="authors[].name")
        if name is not None and name not in authors:
            authors.append(name)
    return authors


def _parse_string_list(value: object, *, field_name: str) -> list[str]:
    if value is None:
        return []
    result: list[str] = []
    for item in _list(value, field_name=field_name):
        text = _optional_string(item, field_name=f"{field_name}[]")
        if text is not None and text not in result:
            result.append(text)
    return result


def _parse_topics(paper: Mapping[str, object]) -> list[str]:
    topics = _parse_string_list(paper.get("fieldsOfStudy"), field_name="fieldsOfStudy")
    raw_s2_topics = paper.get("s2FieldsOfStudy")
    if raw_s2_topics is None:
        return topics
    for item in _list(raw_s2_topics, field_name="s2FieldsOfStudy"):
        topic = _mapping(item, field_name="s2FieldsOfStudy[]")
        category = _optional_string(topic.get("category"), field_name="s2FieldsOfStudy[].category")
        if category is not None and category not in topics:
            topics.append(category)
    return topics


def _open_access_pdf(value: object) -> tuple[str | None, dict[str, JsonValue] | None]:
    pdf = _optional_mapping(value, field_name="openAccessPdf")
    if pdf is None:
        return None, None
    url = _optional_string(pdf.get("url"), field_name="openAccessPdf.url")
    metadata = {str(key): _json_value(item) for key, item in pdf.items()}
    return url, metadata


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in cast(list[object], value)]
    if isinstance(value, dict):
        return {
            str(key): _json_value(item) for key, item in cast(dict[object, object], value).items()
        }
    return str(value)


def parse_semantic_scholar_paper(value: object) -> PaperRecord:
    """Normalize one non-null Semantic Scholar Paper response."""

    paper = _mapping(value, field_name="paper")
    raw_paper_id = _optional_string(paper.get("paperId"), field_name="paperId")
    if raw_paper_id is None:
        raise SourceParseError(
            "Semantic Scholar paper is missing required field 'paperId'",
            source="semantic_scholar",
        )
    try:
        paper_id = normalize_semantic_scholar_id(raw_paper_id)
    except NormalizationError as exc:
        raise SourceParseError(
            f"invalid Semantic Scholar paper ID: {raw_paper_id!r}",
            source="semantic_scholar",
        ) from exc

    title = _optional_string(paper.get("title"), field_name="title")
    if title is None:
        raise SourceParseError(
            f"Semantic Scholar paper {paper_id!r} has no usable title",
            source="semantic_scholar",
        )

    raw_external = _external_id_items(paper.get("externalIds"))
    external_ids, doi, arxiv_id, arxiv_version, acl_id = _normalized_external_ids(
        paper_id, raw_external
    )
    publication_types = _parse_string_list(
        paper.get("publicationTypes"), field_name="publicationTypes"
    )
    pdf_url, pdf_metadata = _open_access_pdf(paper.get("openAccessPdf"))
    is_open_access = _optional_bool(paper.get("isOpenAccess"), field_name="isOpenAccess")
    venue = _optional_string(paper.get("venue"), field_name="venue")
    source_url = _optional_string(paper.get("url"), field_name="url")

    source_metadata: dict[str, JsonValue] = {}
    if paper.get("externalIds") is not None:
        # Preserve the provider's complete identifier payload (including
        # namespaces that Paper Radar does not trust for reconciliation).
        # ``external_ids`` below remains the normalized allow-list used by
        # identity logic, so a future provider key cannot silently become a
        # merge key.
        source_metadata["external_ids"] = _json_value(paper["externalIds"])
    raw_year = paper.get("year")
    if raw_year is not None:
        if isinstance(raw_year, bool) or not isinstance(raw_year, int):
            raise SourceParseError(
                "Semantic Scholar field 'year' must be an integer or null",
                source="semantic_scholar",
            )
        source_metadata["year"] = raw_year
    if publication_types:
        source_metadata["publication_types"] = _json_value(publication_types)
    if pdf_metadata is not None:
        source_metadata["open_access_pdf"] = pdf_metadata
    if paper.get("s2FieldsOfStudy") is not None:
        source_metadata["s2_fields_of_study"] = _json_value(paper["s2FieldsOfStudy"])

    status = (
        PublicationStatus.PUBLISHED if venue or publication_types else PublicationStatus.UNKNOWN
    )
    return PaperRecord(
        title=title,
        abstract=_optional_string(paper.get("abstract"), field_name="abstract"),
        authors=_parse_authors(paper.get("authors")),
        published_at=_parse_date(paper.get("publicationDate")),
        arxiv_id=arxiv_id,
        arxiv_version=arxiv_version,
        doi=doi,
        semantic_scholar_id=paper_id,
        acl_id=acl_id,
        source_name="semantic_scholar",
        source_record_id=paper_id,
        source_url=source_url or f"https://www.semanticscholar.org/paper/{paper_id}",
        pdf_url=pdf_url,
        topics=_parse_topics(paper),
        venue=venue,
        publication_status=status,
        external_ids=external_ids,
        work_type=publication_types[0] if publication_types else None,
        is_open_access=is_open_access,
        full_text_available=pdf_url is not None,
        citation_count=_optional_count(paper.get("citationCount"), field_name="citationCount"),
        influential_citation_count=_optional_count(
            paper.get("influentialCitationCount"), field_name="influentialCitationCount"
        ),
        reference_count=_optional_count(paper.get("referenceCount"), field_name="referenceCount"),
        source_metadata=source_metadata,
    )


class SemanticScholarEnricher:
    """Enrich canonical papers through the Semantic Scholar batch endpoint."""

    name = "semantic_scholar"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_SEMANTIC_SCHOLAR_API_URL,
        api_key: str | None = None,
        batch_size: int = 100,
        request_delay_seconds: float = 1.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_retry_after_seconds: float = 60.0,
        user_agent: str = "PaperRadar/0.1",
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        pacer: RequestPacer | None = None,
    ) -> None:
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError("Semantic Scholar batch size must be between 1 and 500")
        headers = {"x-api-key": api_key.strip()} if api_key and api_key.strip() else {}
        self._http = ResilientHttpClient(
            source=self.name,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_retry_after_seconds=max_retry_after_seconds,
            request_delay_seconds=request_delay_seconds,
            user_agent=user_agent,
            default_headers=headers,
            client=client,
            sleep=sleep,
            pacer=pacer,
        )
        self._batch_size = batch_size

    @property
    def retry_count(self) -> int:
        """Number of retry attempts made by this adapter instance."""

        return self._http.retry_count

    async def __aenter__(self) -> SemanticScholarEnricher:
        await self._http.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    @staticmethod
    def _lookup_for_target(target: EnrichmentTarget) -> str | None:
        try:
            if target.semantic_scholar_id is not None:
                return normalize_semantic_scholar_id(target.semantic_scholar_id)
            if target.arxiv_id is not None:
                return f"ARXIV:{parse_arxiv_id(target.arxiv_id).base_id}"
            if target.doi is not None:
                return f"DOI:{normalize_doi(target.doi)}"
        except NormalizationError as exc:
            raise ValueError(
                f"target {target.canonical_id!r} contains an invalid identifier"
            ) from exc
        return None

    @classmethod
    def _lookups(
        cls, targets: Sequence[EnrichmentTarget]
    ) -> tuple[list[str], dict[str, EnrichmentTarget]]:
        by_lookup: dict[str, EnrichmentTarget] = {}
        for target in targets:
            lookup = cls._lookup_for_target(target)
            if lookup is None:
                continue
            normalized_lookup = lookup.casefold()
            previous = by_lookup.get(normalized_lookup)
            if previous is not None and previous.canonical_id != target.canonical_id:
                raise ValueError(f"Semantic Scholar lookup {lookup!r} belongs to multiple targets")
            by_lookup[normalized_lookup] = target
        ordered = sorted(by_lookup)
        display = [
            cls._lookup_for_target(by_lookup[normalized_lookup]) for normalized_lookup in ordered
        ]
        return [lookup for lookup in display if lookup is not None], by_lookup

    @staticmethod
    def _lookup_identity(lookup: str, record: PaperRecord) -> tuple[str, str, str | None]:
        prefix, separator, raw_identifier = lookup.partition(":")
        try:
            if separator and prefix.casefold() == "doi":
                return "doi", normalize_doi(raw_identifier), record.doi
            if separator and prefix.casefold() == "arxiv":
                return "arxiv", parse_arxiv_id(raw_identifier).base_id, record.arxiv_id
            return (
                "semantic_scholar",
                normalize_semantic_scholar_id(lookup),
                record.semantic_scholar_id,
            )
        except NormalizationError as exc:
            raise SourceParseError(
                f"invalid requested Semantic Scholar lookup {lookup!r}",
                source="semantic_scholar",
            ) from exc

    @staticmethod
    def _record_identifiers(record: PaperRecord) -> dict[str, str]:
        return {
            namespace: value
            for namespace, value in {
                "arxiv": record.arxiv_id,
                "doi": record.doi,
                "semantic_scholar": record.semantic_scholar_id,
                "acl": record.acl_id,
            }.items()
            if value is not None
        }

    @staticmethod
    def _is_all_miss_batch(error: SourceRequestError) -> bool:
        if error.status_code != httpx.codes.BAD_REQUEST or error.response_body is None:
            return False
        try:
            payload = json.loads(error.response_body)
        except json.JSONDecodeError:
            return False
        return isinstance(payload, dict) and payload.get("error") == NO_VALID_PAPER_IDS_ERROR

    async def enrich(
        self,
        targets: Sequence[EnrichmentTarget],
    ) -> AsyncIterator[PaperRecord | ProviderRecordRejection]:
        """Yield exact-identifier enrichment records in deterministic batch order."""

        lookups, by_lookup = self._lookups(targets)
        seen: dict[str, str] = {}
        for chunk in batched(lookups, self._batch_size):
            try:
                payload = await self._http.request_json(
                    "POST",
                    "/paper/batch",
                    params={"fields": ",".join(SEMANTIC_SCHOLAR_FIELDS)},
                    json={"ids": list(chunk)},
                )
            except SourceRequestError as exc:
                if not self._is_all_miss_batch(exc):
                    raise
                # The batch API returns this 400 when every normalized lookup
                # is currently unresolved, while unresolved items in a mixed
                # successful batch are represented as null entries.
                logger.info(
                    "Semantic Scholar batch contains no resolvable paper IDs",
                    extra={
                        "source": self.name,
                        "operation": "enrichment",
                        "batch_size": len(chunk),
                    },
                )
                continue
            results = _list(payload, field_name="batch response")
            if len(results) != len(chunk):
                raise SourceParseError(
                    "Semantic Scholar batch response length does not match its request",
                    source=self.name,
                )
            for lookup, item in zip(chunk, results, strict=True):
                if item is None:
                    continue
                record = parse_semantic_scholar_paper(item)
                target = by_lookup[lookup.casefold()]
                record = record.model_copy(update={"canonical_id": target.canonical_id})
                namespace, expected_value, returned_value = self._lookup_identity(lookup, record)
                if returned_value != expected_value:
                    label = {
                        "arxiv": "arXiv ID",
                        "doi": "DOI",
                        "semantic_scholar": "paper ID",
                    }[namespace]
                    message = f"Semantic Scholar batch response contains a mismatched {label}"
                    yield ProviderRecordRejection(
                        record=record,
                        target_canonical_id=target.canonical_id,
                        requested_lookup=lookup,
                        conflict_type="provider_lookup_mismatch",
                        message=message,
                        incoming_identifiers=self._record_identifiers(record),
                        details={
                            "lookup_namespace": namespace,
                            "expected_value": expected_value,
                            "returned_value": returned_value,
                            "raw_external_ids": record.source_metadata.get("external_ids"),
                        },
                    )
                    continue
                previous_target = seen.get(record.source_record_id)
                if previous_target == target.canonical_id:
                    continue
                seen[record.source_record_id] = target.canonical_id
                # Do not hide a cross-target duplicate. Yielding both exact
                # claims lets the repository detect the multi-canonical bridge
                # and persist a durable reconciliation conflict.
                yield record


# A descriptive alias keeps source-factory naming consistent while retaining
# the class name that makes the provider's enrichment-only role explicit.
SemanticScholarSource = SemanticScholarEnricher


__all__ = [
    "DEFAULT_SEMANTIC_SCHOLAR_API_URL",
    "MAX_BATCH_SIZE",
    "SEMANTIC_SCHOLAR_FIELDS",
    "SemanticScholarEnricher",
    "SemanticScholarSource",
    "parse_semantic_scholar_paper",
]
