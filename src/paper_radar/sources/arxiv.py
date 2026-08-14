"""Async arXiv Atom API adapter.

The legacy arXiv API supports a submitted-date range but not an updated-date
range.  To include replacements of older papers, the adapter combines a
submitted-date query with a category query sorted by ``lastUpdatedDate`` and
applies the exact UTC window locally.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import httpx

from paper_radar.domain.enums import PublicationStatus
from paper_radar.domain.errors import (
    NormalizationError,
    SourceParseError,
    SourceRateLimited,
    SourceRequestError,
    SourceUnavailable,
)
from paper_radar.domain.models import PaperRecord
from paper_radar.ingestion.normalize import (
    ArxivIdentifier,
    normalize_doi,
    normalize_whitespace,
    parse_arxiv_id,
)

logger = logging.getLogger(__name__)

ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"

DEFAULT_ARXIV_API_URL = "https://export.arxiv.org/api/query"
MAX_ARXIV_RESULTS = 30_000
TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

Sleep = Callable[[float], Awaitable[None]]
MonotonicClock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class ArxivFeedPage:
    """One parsed Atom page and its OpenSearch pagination metadata."""

    records: tuple[PaperRecord, ...]
    total_results: int
    start_index: int
    items_per_page: int


class RequestPacer:
    """Serialize requests and enforce a minimum interval between starts."""

    def __init__(
        self,
        minimum_interval_seconds: float,
        *,
        sleep: Sleep = asyncio.sleep,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        if minimum_interval_seconds < 0:
            msg = "minimum request interval cannot be negative"
            raise ValueError(msg)
        self._minimum_interval = minimum_interval_seconds
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_started_at: float | None = None
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        """Wait until one request may start, holding a process-local lock."""

        async with self._lock:
            now = self._monotonic()
            if self._last_started_at is not None:
                remaining = self._minimum_interval - (now - self._last_started_at)
                if remaining > 0:
                    await self._sleep(remaining)
            self._last_started_at = self._monotonic()


def _element_text(element: ElementTree.Element | None) -> str | None:
    if element is None or element.text is None:
        return None
    value = normalize_whitespace(element.text)
    return value or None


def _required_text(
    parent: ElementTree.Element,
    path: str,
    *,
    field_name: str,
) -> str:
    value = _element_text(parent.find(path))
    if value is None:
        raise SourceParseError(
            f"arXiv entry is missing required field {field_name!r}", source="arxiv"
        )
    return value


def _parse_datetime(value: str, *, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SourceParseError(
            f"invalid arXiv {field_name} timestamp: {value!r}", source="arxiv"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SourceParseError(
            f"arXiv {field_name} timestamp has no timezone: {value!r}", source="arxiv"
        )
    return parsed.astimezone(UTC)


def _parse_count(root: ElementTree.Element, local_name: str) -> int:
    raw = _element_text(root.find(f"{{{OPENSEARCH_NS}}}{local_name}"))
    if raw is None:
        raise SourceParseError(
            f"arXiv Atom feed is missing OpenSearch {local_name}", source="arxiv"
        )
    try:
        value = int(raw)
    except ValueError as exc:
        raise SourceParseError(f"invalid OpenSearch {local_name}: {raw!r}", source="arxiv") from exc
    if value < 0:
        raise SourceParseError(f"negative OpenSearch {local_name}: {value}", source="arxiv")
    return value


def _identifier_from_entry(
    raw_entry_id: str,
    links: Sequence[ElementTree.Element],
) -> ArxivIdentifier:
    try:
        selected = parse_arxiv_id(raw_entry_id)
    except NormalizationError as exc:
        raise SourceParseError(f"invalid arXiv entry id: {raw_entry_id!r}", source="arxiv") from exc

    observed_versions = {selected.version} if selected.version is not None else set()
    for link in links:
        href = link.get("href")
        if not href:
            continue
        try:
            candidate = parse_arxiv_id(href)
        except NormalizationError:
            continue
        if candidate.base_id != selected.base_id:
            raise SourceParseError(
                "arXiv entry links identify a different work than the entry id",
                source="arxiv",
            )
        if candidate.version is not None:
            observed_versions.add(candidate.version)

    if len(observed_versions) > 1:
        raise SourceParseError(
            "arXiv entry contains contradictory version suffixes", source="arxiv"
        )
    if selected.version is None and observed_versions:
        selected = ArxivIdentifier(selected.base_id, observed_versions.pop())
    return selected


def _parse_entry(entry: ElementTree.Element) -> PaperRecord:
    raw_entry_id = _required_text(
        entry,
        f"{{{ATOM_NS}}}id",
        field_name="id",
    )
    title = _required_text(
        entry,
        f"{{{ATOM_NS}}}title",
        field_name="title",
    )
    published_raw = _required_text(
        entry,
        f"{{{ATOM_NS}}}published",
        field_name="published",
    )
    updated_raw = _required_text(
        entry,
        f"{{{ATOM_NS}}}updated",
        field_name="updated",
    )

    links = entry.findall(f"{{{ATOM_NS}}}link")
    identifier = _identifier_from_entry(raw_entry_id, links)

    source_url: str | None = None
    pdf_url: str | None = None
    for link in links:
        href = link.get("href")
        if not href:
            continue
        rel = (link.get("rel") or "").casefold()
        media_type = (link.get("type") or "").casefold()
        link_title = (link.get("title") or "").casefold()
        if source_url is None and (rel == "alternate" or media_type == "text/html"):
            source_url = href
        if pdf_url is None and (
            link_title == "pdf" or media_type == "application/pdf" or "/pdf/" in href
        ):
            pdf_url = href

    authors: list[str] = []
    for author in entry.findall(f"{{{ATOM_NS}}}author"):
        name = _element_text(author.find(f"{{{ATOM_NS}}}name"))
        if name is None:
            logger.warning(
                "Ignoring arXiv author without a name",
                extra={"source": "arxiv", "source_record_id": identifier.versioned_id},
            )
            continue
        authors.append(name)

    categories: list[str] = []
    for category in entry.findall(f"{{{ATOM_NS}}}category"):
        term = normalize_whitespace(category.get("term") or "")
        if term and term not in categories:
            categories.append(term)

    primary = entry.find(f"{{{ARXIV_NS}}}primary_category")
    primary_term = normalize_whitespace(primary.get("term") or "") if primary is not None else ""
    if primary_term and primary_term not in categories:
        categories.insert(0, primary_term)

    doi: str | None = None
    raw_doi = _element_text(entry.find(f"{{{ARXIV_NS}}}doi"))
    if raw_doi is not None:
        try:
            doi = normalize_doi(raw_doi)
        except NormalizationError:
            logger.warning(
                "Ignoring malformed optional arXiv DOI",
                extra={"source": "arxiv", "source_record_id": identifier.versioned_id},
            )

    venue = _element_text(entry.find(f"{{{ARXIV_NS}}}journal_ref"))
    abstract = _element_text(entry.find(f"{{{ATOM_NS}}}summary"))

    return PaperRecord(
        title=title,
        abstract=abstract,
        authors=authors,
        published_at=_parse_datetime(published_raw, field_name="published"),
        updated_at=_parse_datetime(updated_raw, field_name="updated"),
        arxiv_id=identifier.base_id,
        arxiv_version=identifier.version,
        doi=doi,
        source_name="arxiv",
        source_record_id=identifier.versioned_id,
        source_url=source_url or raw_entry_id,
        pdf_url=pdf_url,
        categories=categories,
        venue=venue,
        publication_status=PublicationStatus.PREPRINT,
    )


def parse_atom_response(content: bytes | str) -> ArxivFeedPage:
    """Parse one arXiv Atom page into typed, normalized domain records."""

    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise SourceParseError("malformed arXiv Atom response", source="arxiv") from exc

    if root.tag != f"{{{ATOM_NS}}}feed":
        raise SourceParseError("arXiv response is not an Atom feed", source="arxiv")

    entries = root.findall(f"{{{ATOM_NS}}}entry")
    for entry in entries:
        title = _element_text(entry.find(f"{{{ATOM_NS}}}title"))
        entry_id = _element_text(entry.find(f"{{{ATOM_NS}}}id"))
        if title == "Error" and entry_id is not None and "/api/errors" in entry_id:
            summary = _element_text(entry.find(f"{{{ATOM_NS}}}summary"))
            raise SourceRequestError(summary or "arXiv returned an API error feed", source="arxiv")

    records = tuple(_parse_entry(entry) for entry in entries)
    return ArxivFeedPage(
        records=records,
        total_results=_parse_count(root, "totalResults"),
        start_index=_parse_count(root, "startIndex"),
        items_per_page=_parse_count(root, "itemsPerPage"),
    )


class ArxivSource:
    """Official arXiv API adapter with pagination, throttling, and bounded retry."""

    name = "arxiv"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_ARXIV_API_URL,
        categories: Sequence[str],
        page_size: int = 100,
        request_delay_seconds: float = 3.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_retry_after_seconds: float = 60.0,
        user_agent: str = "PaperRadar/0.1",
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        pacer: RequestPacer | None = None,
    ) -> None:
        if not categories:
            raise ValueError("at least one arXiv category is required")
        if not 1 <= page_size <= 2_000:
            raise ValueError("arXiv page size must be between 1 and 2000")
        if timeout_seconds <= 0:
            raise ValueError("arXiv timeout must be positive")
        if max_retries < 0:
            raise ValueError("arXiv max retries cannot be negative")
        if max_retry_after_seconds <= 0:
            raise ValueError("arXiv maximum Retry-After must be positive")

        cleaned_categories = tuple(dict.fromkeys(category.strip() for category in categories))
        if any(not category for category in cleaned_categories):
            raise ValueError("arXiv categories cannot be blank")

        self._base_url = base_url
        self._categories = cleaned_categories
        self._page_size = page_size
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._max_retry_after = max_retry_after_seconds
        self._user_agent = user_agent
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._pacer = pacer or RequestPacer(request_delay_seconds, sleep=sleep)
        self._retry_count = 0

    @property
    def retry_count(self) -> int:
        """Number of retry attempts made by this adapter instance."""

        return self._retry_count

    async def __aenter__(self) -> ArxivSource:
        await self._get_client()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
                headers={"User-Agent": self._user_agent},
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            )
        return self._client

    @property
    def _category_query(self) -> str:
        clauses = " OR ".join(f"cat:{category}" for category in self._categories)
        return f"({clauses})"

    @staticmethod
    def _query_minute(value: datetime, *, round_up: bool) -> str:
        utc_value = value.astimezone(UTC)
        if round_up and (utc_value.second or utc_value.microsecond):
            utc_value = utc_value.replace(second=0, microsecond=0) + timedelta(minutes=1)
        else:
            utc_value = utc_value.replace(second=0, microsecond=0)
        return utc_value.strftime("%Y%m%d%H%M")

    def _submission_query(self, since: datetime, until: datetime) -> str:
        lower = self._query_minute(since, round_up=False)
        upper = self._query_minute(until, round_up=True)
        return f"{self._category_query} AND submittedDate:[{lower} TO {upper}]"

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            value = float(raw)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(raw)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            value = (retry_at.astimezone(UTC) - datetime.now(UTC)).total_seconds()
        return max(0.0, value)

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        return min(float(2**attempt), 30.0)

    async def _request(self, params: dict[str, str | int]) -> httpx.Response:
        client = await self._get_client()
        for attempt in range(self._max_retries + 1):
            await self._pacer.wait()
            try:
                response = await client.get(self._base_url, params=params)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise SourceUnavailable(
                        f"arXiv request failed after {attempt + 1} attempts",
                        source=self.name,
                    ) from exc
                self._retry_count += 1
                delay = self._backoff_seconds(attempt)
                logger.warning(
                    "Retrying transient arXiv transport failure",
                    extra={"source": self.name, "retry_number": attempt + 1},
                )
                await self._sleep(delay)
                continue

            if response.status_code == httpx.codes.OK:
                return response

            is_transient = response.status_code in TRANSIENT_STATUSES or response.status_code >= 500
            if is_transient and attempt < self._max_retries:
                retry_after = self._retry_after_seconds(response)
                if retry_after is not None and retry_after > self._max_retry_after:
                    message = (
                        f"arXiv requested a {retry_after:g}s retry delay, exceeding the "
                        f"configured {self._max_retry_after:g}s ceiling"
                    )
                    if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                        raise SourceRateLimited(
                            message,
                            source=self.name,
                            retry_after=retry_after,
                            status_code=response.status_code,
                        )
                    raise SourceUnavailable(
                        message,
                        source=self.name,
                        status_code=response.status_code,
                    )
                self._retry_count += 1
                # A normal three-second request interval is not a recovery
                # window once arXiv has started returning 429. If the server
                # omits Retry-After, use the existing bounded ceiling as a
                # conservative cooldown without adding more attempts.
                rate_limit_fallback = (
                    self._max_retry_after
                    if response.status_code == httpx.codes.TOO_MANY_REQUESTS and retry_after is None
                    else 0.0
                )
                delay = max(
                    self._backoff_seconds(attempt),
                    retry_after or rate_limit_fallback,
                )
                logger.warning(
                    "Retrying transient arXiv HTTP response",
                    extra={
                        "source": self.name,
                        "retry_number": attempt + 1,
                        "status_code": response.status_code,
                        "retry_delay_seconds": delay,
                    },
                )
                await self._sleep(delay)
                continue

            if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                raise SourceRateLimited(
                    f"arXiv rate limit persisted after {attempt + 1} attempts",
                    source=self.name,
                    retry_after=self._retry_after_seconds(response),
                    status_code=response.status_code,
                )
            if is_transient:
                raise SourceUnavailable(
                    f"arXiv returned HTTP {response.status_code} after {attempt + 1} attempts",
                    source=self.name,
                    status_code=response.status_code,
                )
            raise SourceRequestError(
                f"arXiv rejected the query with HTTP {response.status_code}",
                source=self.name,
                status_code=response.status_code,
            )

        raise AssertionError("bounded arXiv retry loop exhausted unexpectedly")

    async def _iter_query(
        self,
        *,
        search_query: str,
        sort_by: str,
        since: datetime,
        until: datetime,
        timestamp_field: str,
        stop_after_since: bool,
    ) -> AsyncIterator[PaperRecord]:
        start = 0
        page_fingerprints: set[tuple[str, ...]] = set()

        while start < MAX_ARXIV_RESULTS:
            response = await self._request(
                {
                    "search_query": search_query,
                    "start": start,
                    "max_results": self._page_size,
                    "sortBy": sort_by,
                    "sortOrder": "descending",
                }
            )
            page = parse_atom_response(response.content)
            if not page.records:
                return

            fingerprint = tuple(record.source_record_id for record in page.records)
            if fingerprint in page_fingerprints:
                raise SourceParseError("arXiv repeated a page while paginating", source=self.name)
            page_fingerprints.add(fingerprint)

            reached_older_records = False
            for record in page.records:
                timestamp = getattr(record, timestamp_field)
                if timestamp is None:
                    raise SourceParseError(
                        f"arXiv record {record.source_record_id!r} has no {timestamp_field}",
                        source=self.name,
                    )
                if timestamp < since:
                    if stop_after_since:
                        reached_older_records = True
                        break
                    continue
                if timestamp >= until:
                    continue
                yield record

            returned = len(page.records)
            start += returned
            if reached_older_records:
                return
            if start >= page.total_results or returned < self._page_size:
                return

        raise SourceUnavailable(
            "arXiv pagination reached the 30,000-result API limit before the window ended",
            source=self.name,
        )

    @staticmethod
    def _is_newer(record: PaperRecord, previous: PaperRecord) -> bool:
        if (
            record.arxiv_version is not None
            and previous.arxiv_version is not None
            and record.arxiv_version != previous.arxiv_version
        ):
            return record.arxiv_version > previous.arxiv_version
        if record.updated_at is None:
            return False
        if previous.updated_at is None:
            return True
        return record.updated_at > previous.updated_at

    async def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]:
        """Yield each relevant arXiv work at its newest observed version."""

        if since.tzinfo is None or since.utcoffset() is None:
            raise ValueError("since must be timezone-aware")
        if until.tzinfo is None or until.utcoffset() is None:
            raise ValueError("until must be timezone-aware")
        since_utc = since.astimezone(UTC)
        until_utc = until.astimezone(UTC)
        if since_utc >= until_utc:
            raise ValueError("since must be earlier than until")

        seen: dict[str, PaperRecord] = {}
        async for record in self._iter_query(
            search_query=self._submission_query(since_utc, until_utc),
            sort_by="submittedDate",
            since=since_utc,
            until=until_utc,
            timestamp_field="published_at",
            stop_after_since=False,
        ):
            previous = seen.get(record.arxiv_id or "")
            if previous is None or self._is_newer(record, previous):
                seen[record.arxiv_id or record.source_record_id] = record
                yield record

        async for record in self._iter_query(
            search_query=self._category_query,
            sort_by="lastUpdatedDate",
            since=since_utc,
            until=until_utc,
            timestamp_field="updated_at",
            stop_after_since=True,
        ):
            key = record.arxiv_id or record.source_record_id
            previous = seen.get(key)
            if previous is None or self._is_newer(record, previous):
                seen[key] = record
                yield record
