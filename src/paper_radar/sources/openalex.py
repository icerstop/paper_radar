"""OpenAlex discovery and exact-identifier enrichment adapter."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, date, datetime
from itertools import batched
from typing import cast

import httpx

from paper_radar.domain.enums import PublicationStatus
from paper_radar.domain.errors import NormalizationError, SourceParseError
from paper_radar.domain.models import EnrichmentTarget, JsonValue, PaperRecord
from paper_radar.ingestion.normalize import (
    normalize_doi,
    normalize_openalex_id,
    normalize_whitespace,
    parse_arxiv_id,
)
from paper_radar.sources.http import RequestPacer, ResilientHttpClient, Sleep

logger = logging.getLogger(__name__)

DEFAULT_OPENALEX_API_URL = "https://api.openalex.org"
MAX_OR_VALUES = 100

# OpenAlex ``select`` only accepts root-level fields.  ``concepts`` is
# deprecated in favor of Topics, but it is still exposed and retained as raw
# provider provenance while Topics remain the canonical subject vocabulary.
OPENALEX_WORK_FIELDS = (
    "id",
    "ids",
    "doi",
    "title",
    "display_name",
    "abstract_inverted_index",
    "authorships",
    "publication_date",
    "primary_location",
    "best_oa_location",
    "locations",
    "type",
    "topics",
    "concepts",
    "language",
    "open_access",
    "cited_by_count",
    "referenced_works_count",
    "has_fulltext",
    "has_content",
    "content_urls",
    "is_retracted",
    "updated_date",
)


def _mapping(value: object, *, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise SourceParseError(
            f"OpenAlex field {field_name!r} must be an object", source="openalex"
        )
    return cast(dict[str, object], value)


def _optional_mapping(value: object, *, field_name: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    return _mapping(value, field_name=field_name)


def _list(value: object, *, field_name: str) -> list[object]:
    if not isinstance(value, list):
        raise SourceParseError(f"OpenAlex field {field_name!r} must be an array", source="openalex")
    return cast(list[object], value)


def _optional_string(value: object, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SourceParseError(
            f"OpenAlex field {field_name!r} must be a string or null", source="openalex"
        )
    normalized = normalize_whitespace(value)
    return normalized or None


def _optional_bool(value: object, *, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise SourceParseError(
            f"OpenAlex field {field_name!r} must be a boolean or null", source="openalex"
        )
    return value


def _optional_count(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SourceParseError(
            f"OpenAlex field {field_name!r} must be a non-negative integer or null",
            source="openalex",
        )
    return value


def _parse_date(value: object, *, field_name: str) -> datetime | None:
    text = _optional_string(value, field_name=field_name)
    if text is None:
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise SourceParseError(
            f"invalid OpenAlex {field_name}: {text!r}", source="openalex"
        ) from exc
    return datetime(parsed.year, parsed.month, parsed.day, tzinfo=UTC)


def _parse_timestamp(value: object, *, field_name: str) -> datetime | None:
    text = _optional_string(value, field_name=field_name)
    if text is None:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SourceParseError(
            f"invalid OpenAlex {field_name}: {text!r}", source="openalex"
        ) from exc
    # OpenAlex documents ``updated_date`` as UTC but its live API currently
    # serializes this field without a ``Z`` or numeric offset.
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def reconstruct_abstract(value: object) -> str | None:
    """Reconstruct text from OpenAlex's inverted abstract index."""

    if value is None:
        return None
    index = _mapping(value, field_name="abstract_inverted_index")
    positioned: dict[int, str] = {}
    for raw_token, raw_positions in index.items():
        token = normalize_whitespace(raw_token)
        if not token:
            continue
        for raw_position in _list(raw_positions, field_name=f"abstract_inverted_index.{raw_token}"):
            if isinstance(raw_position, bool) or not isinstance(raw_position, int):
                raise SourceParseError(
                    "OpenAlex abstract positions must be integers", source="openalex"
                )
            if raw_position < 0 or raw_position in positioned:
                raise SourceParseError(
                    "OpenAlex abstract positions must be unique non-negative integers",
                    source="openalex",
                )
            positioned[raw_position] = token
    if not positioned:
        return None
    return " ".join(token for _, token in sorted(positioned.items()))


def _normalize_optional_doi(value: object, *, field_name: str) -> str | None:
    text = _optional_string(value, field_name=field_name)
    if text is None:
        return None
    try:
        return normalize_doi(text)
    except NormalizationError:
        logger.warning("Ignoring malformed optional OpenAlex DOI", extra={"field": field_name})
        return None


def _parse_doi(work: Mapping[str, object]) -> str | None:
    root_doi = _normalize_optional_doi(work.get("doi"), field_name="doi")
    ids = _optional_mapping(work.get("ids"), field_name="ids")
    ids_doi = (
        _normalize_optional_doi(ids.get("doi"), field_name="ids.doi") if ids is not None else None
    )
    if root_doi is not None and ids_doi is not None and root_doi != ids_doi:
        raise SourceParseError(
            "OpenAlex work contains contradictory DOI identifiers", source="openalex"
        )
    return root_doi or ids_doi


def _location_urls(location: Mapping[str, object] | None) -> tuple[str | None, str | None]:
    if location is None:
        return None, None
    landing = _optional_string(
        location.get("landing_page_url"), field_name="location.landing_page_url"
    )
    pdf = _optional_string(location.get("pdf_url"), field_name="location.pdf_url")
    return landing, pdf


def _locations(work: Mapping[str, object]) -> list[Mapping[str, object]]:
    raw_locations = work.get("locations")
    if raw_locations is None:
        return []
    return [
        _mapping(item, field_name="locations[]")
        for item in _list(raw_locations, field_name="locations")
    ]


def _parse_arxiv(work: Mapping[str, object]) -> tuple[str | None, int | None]:
    candidates: list[tuple[str, int | None]] = []
    for location in _locations(work):
        for field_name in ("landing_page_url", "pdf_url"):
            url = location.get(field_name)
            if not isinstance(url, str) or "arxiv.org" not in url.casefold():
                continue
            try:
                identifier = parse_arxiv_id(url)
            except NormalizationError:
                continue
            candidates.append((identifier.base_id, identifier.version))
    if not candidates:
        return None, None
    base_ids = {base_id for base_id, _ in candidates}
    if len(base_ids) != 1:
        raise SourceParseError(
            "OpenAlex work contains locations for contradictory arXiv identifiers",
            source="openalex",
        )
    versions = [version for _, version in candidates if version is not None]
    return candidates[0][0], max(versions) if versions else None


def _parse_authors(work: Mapping[str, object]) -> list[str]:
    raw_authorships = work.get("authorships")
    if raw_authorships is None:
        return []
    authors: list[str] = []
    for item in _list(raw_authorships, field_name="authorships"):
        authorship = _mapping(item, field_name="authorships[]")
        raw_name = _optional_string(
            authorship.get("raw_author_name"), field_name="authorships[].raw_author_name"
        )
        author = _optional_mapping(authorship.get("author"), field_name="authorships[].author")
        display_name = (
            _optional_string(author.get("display_name"), field_name="authorships[].author.name")
            if author is not None
            else None
        )
        name = raw_name or display_name
        if name is not None and name not in authors:
            authors.append(name)
    return authors


def _parse_topics(work: Mapping[str, object]) -> list[str]:
    raw_topics = work.get("topics")
    if raw_topics is None:
        return []
    topics: list[str] = []
    for item in _list(raw_topics, field_name="topics"):
        topic = _mapping(item, field_name="topics[]")
        name = _optional_string(topic.get("display_name"), field_name="topics[].display_name")
        if name is not None and name not in topics:
            topics.append(name)
    return topics


def _parse_venue(primary_location: Mapping[str, object] | None) -> str | None:
    if primary_location is None:
        return None
    source = _optional_mapping(primary_location.get("source"), field_name="primary_location.source")
    if source is None:
        return None
    return _optional_string(source.get("display_name"), field_name="primary_location.source.name")


def _parse_fulltext_available(work: Mapping[str, object]) -> bool | None:
    has_fulltext = _optional_bool(work.get("has_fulltext"), field_name="has_fulltext")
    if has_fulltext is not None:
        return has_fulltext
    raw_content = work.get("has_content")
    if raw_content is None:
        return None
    # Current OpenAlex Works expose an object with per-format availability.
    # Accept the former boolean shape defensively for older saved fixtures.
    if isinstance(raw_content, bool):
        return raw_content
    content = _mapping(raw_content, field_name="has_content")
    availability = [
        value
        for key in ("pdf", "grobid_xml")
        if (value := _optional_bool(content.get(key), field_name=f"has_content.{key}")) is not None
    ]
    return any(availability) if availability else None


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


def parse_openalex_work(value: object) -> PaperRecord:
    """Normalize one OpenAlex Work payload without applying merge precedence."""

    work = _mapping(value, field_name="work")
    raw_id = _optional_string(work.get("id"), field_name="id")
    if raw_id is None:
        raise SourceParseError("OpenAlex work is missing required field 'id'", source="openalex")
    try:
        openalex_id = normalize_openalex_id(raw_id)
    except NormalizationError as exc:
        raise SourceParseError(f"invalid OpenAlex Work id: {raw_id!r}", source="openalex") from exc
    raw_ids = _optional_mapping(work.get("ids"), field_name="ids")
    ids_openalex = (
        _optional_string(raw_ids.get("openalex"), field_name="ids.openalex")
        if raw_ids is not None
        else None
    )
    if ids_openalex is not None:
        try:
            normalized_ids_openalex = normalize_openalex_id(ids_openalex)
        except NormalizationError as exc:
            raise SourceParseError(
                f"invalid OpenAlex ids.openalex value: {ids_openalex!r}",
                source="openalex",
            ) from exc
        if normalized_ids_openalex != openalex_id:
            raise SourceParseError(
                "OpenAlex work contains contradictory Work identifiers", source="openalex"
            )

    title = _optional_string(work.get("title"), field_name="title") or _optional_string(
        work.get("display_name"), field_name="display_name"
    )
    if title is None:
        raise SourceParseError(
            f"OpenAlex work {openalex_id!r} has no usable title", source="openalex"
        )

    doi = _parse_doi(work)
    arxiv_id, arxiv_version = _parse_arxiv(work)
    primary_location = _optional_mapping(
        work.get("primary_location"), field_name="primary_location"
    )
    best_oa_location = _optional_mapping(
        work.get("best_oa_location"), field_name="best_oa_location"
    )
    primary_landing, primary_pdf = _location_urls(primary_location)
    oa_landing, oa_pdf = _location_urls(best_oa_location)
    work_type = _optional_string(work.get("type"), field_name="type")
    is_retracted = _optional_bool(work.get("is_retracted"), field_name="is_retracted")

    open_access = _optional_mapping(work.get("open_access"), field_name="open_access")
    is_oa = (
        _optional_bool(open_access.get("is_oa"), field_name="open_access.is_oa")
        if open_access is not None
        else None
    )
    oa_status = (
        _optional_string(open_access.get("oa_status"), field_name="open_access.oa_status")
        if open_access is not None
        else None
    )

    has_fulltext = _parse_fulltext_available(work)

    external_ids: dict[str, str] = {"openalex": openalex_id}
    if doi is not None:
        external_ids["doi"] = doi
    if arxiv_id is not None:
        external_ids["arxiv"] = arxiv_id
    if raw_ids is not None:
        for namespace in ("mag", "pmid", "pmcid"):
            raw_value = raw_ids.get(namespace)
            if isinstance(raw_value, (str, int)) and not isinstance(raw_value, bool):
                external_ids[namespace] = str(raw_value)

    if is_retracted:
        publication_status = PublicationStatus.RETRACTED
    elif work_type == "preprint":
        publication_status = PublicationStatus.PREPRINT
    else:
        publication_status = PublicationStatus.PUBLISHED

    source_metadata: dict[str, JsonValue] = {}
    for field_name in (
        "ids",
        "topics",
        "primary_location",
        "best_oa_location",
        "locations",
        "open_access",
        "has_content",
        "has_fulltext",
        "content_url",
        "concepts",
        # Retain compatibility with archived pre-2026 payloads.
        "content_urls",
    ):
        if work.get(field_name) is not None:
            source_metadata[field_name] = _json_value(work[field_name])

    return PaperRecord(
        title=title,
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        authors=_parse_authors(work),
        published_at=_parse_date(work.get("publication_date"), field_name="publication_date"),
        arxiv_id=arxiv_id,
        arxiv_version=arxiv_version,
        doi=doi,
        openalex_id=openalex_id,
        source_name="openalex",
        source_record_id=openalex_id,
        source_url=primary_landing or oa_landing or f"https://openalex.org/{openalex_id}",
        pdf_url=oa_pdf or primary_pdf,
        topics=_parse_topics(work),
        venue=_parse_venue(primary_location),
        publication_status=publication_status,
        external_ids=external_ids,
        work_type=work_type,
        language=_optional_string(work.get("language"), field_name="language"),
        is_open_access=is_oa,
        open_access_status=oa_status,
        full_text_available=has_fulltext,
        is_retracted=is_retracted,
        provider_updated_at=_parse_timestamp(work.get("updated_date"), field_name="updated_date"),
        citation_count=_optional_count(work.get("cited_by_count"), field_name="cited_by_count"),
        reference_count=_optional_count(
            work.get("referenced_works_count"), field_name="referenced_works_count"
        ),
        source_metadata=source_metadata,
    )


class OpenAlexSource:
    """Discover OpenAlex works and enrich known papers by exact identifiers."""

    name = "openalex"

    def __init__(
        self,
        *,
        search_terms: Sequence[str],
        base_url: str = DEFAULT_OPENALEX_API_URL,
        api_key: str | None = None,
        page_size: int = 100,
        request_delay_seconds: float = 0.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_retry_after_seconds: float = 60.0,
        max_pages_per_query: int = 100,
        user_agent: str = "PaperRadar/0.1",
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        pacer: RequestPacer | None = None,
    ) -> None:
        if not 1 <= page_size <= 100:
            raise ValueError("OpenAlex page size must be between 1 and 100")
        if max_pages_per_query < 1:
            raise ValueError("OpenAlex max pages per query must be positive")
        cleaned_terms = tuple(dict.fromkeys(term.strip() for term in search_terms))
        if not cleaned_terms or any(not term for term in cleaned_terms):
            raise ValueError("at least one non-blank OpenAlex search term is required")

        self._http = ResilientHttpClient(
            source=self.name,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_retry_after_seconds=max_retry_after_seconds,
            request_delay_seconds=request_delay_seconds,
            user_agent=user_agent,
            default_headers={},
            client=client,
            sleep=sleep,
            pacer=pacer,
        )
        self._search_terms = cleaned_terms
        self._page_size = page_size
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._max_pages_per_query = max_pages_per_query

    @property
    def retry_count(self) -> int:
        """Number of retry attempts made by this adapter instance."""

        return self._http.retry_count

    async def __aenter__(self) -> OpenAlexSource:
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

    @property
    def _search_query(self) -> str:
        escaped = (term.replace('"', r"\"") for term in self._search_terms)
        return " OR ".join(f'"{term}"' for term in escaped)

    async def _iter_works(self, params: Mapping[str, str | int]) -> AsyncIterator[PaperRecord]:
        cursor = "*"
        seen_cursors = {cursor}
        page_count = 0
        while True:
            page_count += 1
            request_params: dict[str, str | int] = {**params, "cursor": cursor}
            if self._api_key is not None:
                request_params["api_key"] = self._api_key
            payload = await self._http.request_json("GET", "/works", params=request_params)
            envelope = _mapping(payload, field_name="response")
            results = _list(envelope.get("results"), field_name="results")
            for item in results:
                yield parse_openalex_work(item)

            meta = _mapping(envelope.get("meta"), field_name="meta")
            next_cursor = _optional_string(meta.get("next_cursor"), field_name="meta.next_cursor")
            if next_cursor is None or not results:
                return
            if next_cursor in seen_cursors:
                raise SourceParseError(
                    "OpenAlex repeated a cursor while paginating", source=self.name
                )
            if page_count >= self._max_pages_per_query:
                raise SourceParseError(
                    f"OpenAlex pagination exceeded {self._max_pages_per_query} pages",
                    source=self.name,
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    async def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]:
        """Yield discovered works in the requested half-open UTC publication window."""

        if since.tzinfo is None or since.utcoffset() is None:
            raise ValueError("since must be timezone-aware")
        if until.tzinfo is None or until.utcoffset() is None:
            raise ValueError("until must be timezone-aware")
        since_utc = since.astimezone(UTC)
        until_utc = until.astimezone(UTC)
        if since_utc >= until_utc:
            raise ValueError("since must be earlier than until")

        params: dict[str, str | int] = {
            "search": self._search_query,
            "filter": (
                f"from_publication_date:{since_utc.date().isoformat()},"
                f"to_publication_date:{until_utc.date().isoformat()}"
            ),
            "corpus": "core",
            "sort": "publication_date:desc",
            "per_page": self._page_size,
            "select": ",".join(OPENALEX_WORK_FIELDS),
        }
        seen: set[str] = set()
        async for record in self._iter_works(params):
            if record.openalex_id in seen:
                continue
            if record.openalex_id is not None:
                seen.add(record.openalex_id)
            if record.published_at is None:
                continue
            if since_utc <= record.published_at < until_utc:
                yield record

    @staticmethod
    def _target_index(
        targets: Sequence[EnrichmentTarget],
    ) -> dict[tuple[str, str], EnrichmentTarget]:
        index: dict[tuple[str, str], EnrichmentTarget] = {}
        for target in targets:
            identifiers: list[tuple[str, str]] = []
            try:
                if target.openalex_id is not None:
                    identifiers.append(("openalex", normalize_openalex_id(target.openalex_id)))
                if target.doi is not None:
                    identifiers.append(("doi", normalize_doi(target.doi)))
                if target.arxiv_id is not None:
                    identifiers.append(("arxiv", parse_arxiv_id(target.arxiv_id).base_id))
            except NormalizationError as exc:
                raise ValueError(
                    f"target {target.canonical_id!r} contains an invalid identifier"
                ) from exc
            for key in identifiers:
                previous = index.get(key)
                if previous is not None and previous.canonical_id != target.canonical_id:
                    raise ValueError(
                        f"identifier {key[0]}:{key[1]} belongs to multiple canonical targets"
                    )
                index[key] = target
        return index

    @staticmethod
    def _record_target(
        record: PaperRecord,
        index: Mapping[tuple[str, str], EnrichmentTarget],
    ) -> EnrichmentTarget | None:
        keys: list[tuple[str, str]] = []
        if record.openalex_id is not None:
            keys.append(("openalex", record.openalex_id))
        if record.doi is not None:
            keys.append(("doi", record.doi))
        if record.arxiv_id is not None:
            keys.append(("arxiv", record.arxiv_id))
        matches = {index[key].canonical_id: index[key] for key in keys if key in index}
        if len(matches) > 1:
            raise SourceParseError(
                f"OpenAlex work {record.source_record_id!r} maps contradictory exact identifiers",
                source="openalex",
            )
        return next(iter(matches.values()), None)

    async def enrich(self, targets: Sequence[EnrichmentTarget]) -> AsyncIterator[PaperRecord]:
        """Enrich targets using only exact OpenAlex, DOI, or arXiv-location filters."""

        index = self._target_index(targets)
        filters = (
            ("openalex", "openalex"),
            ("doi", "doi"),
            ("arxiv", "locations.landing_page_url"),
        )
        seen: set[str] = set()
        for namespace, filter_name in filters:
            values = sorted(value for kind, value in index if kind == namespace)
            for chunk in batched(values, MAX_OR_VALUES):
                if namespace == "arxiv":
                    query_values = [f"https://arxiv.org/abs/{value}" for value in chunk]
                else:
                    query_values = list(chunk)
                params: dict[str, str | int] = {
                    "filter": f"{filter_name}:{'|'.join(query_values)}",
                    "corpus": "core",
                    "per_page": self._page_size,
                    "select": ",".join(OPENALEX_WORK_FIELDS),
                }
                async for record in self._iter_works(params):
                    if record.source_record_id in seen:
                        continue
                    target = self._record_target(record, index)
                    if target is None:
                        raise SourceParseError(
                            f"OpenAlex returned unrelated work {record.source_record_id!r} "
                            "for an exact identifier query",
                            source=self.name,
                        )
                    seen.add(record.source_record_id)
                    yield record.model_copy(update={"canonical_id": target.canonical_id})


__all__ = [
    "DEFAULT_OPENALEX_API_URL",
    "OPENALEX_WORK_FIELDS",
    "OpenAlexSource",
    "parse_openalex_work",
    "reconstruct_abstract",
]
