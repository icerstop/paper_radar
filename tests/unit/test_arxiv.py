from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from paper_radar.domain.errors import SourceParseError, SourceRateLimited, SourceRequestError
from paper_radar.sources.arxiv import ArxivSource, RequestPacer, parse_atom_response

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _entry(arxiv_id: str, *, published: str, updated: str) -> str:
    return f"""
    <entry>
      <id>https://arxiv.org/abs/{arxiv_id}</id>
      <updated>{updated}</updated>
      <published>{published}</published>
      <title>Synthetic {arxiv_id}</title>
      <summary>Fixture abstract.</summary>
      <author><name>Fixture Author</name></author>
      <category term="cs.CL" />
      <link rel="alternate" href="https://arxiv.org/abs/{arxiv_id}" />
    </entry>
    """


def _feed(*, entries: str, total: int, start: int, items: int) -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
      <opensearch:totalResults>{total}</opensearch:totalResults>
      <opensearch:startIndex>{start}</opensearch:startIndex>
      <opensearch:itemsPerPage>{items}</opensearch:itemsPerPage>
      {entries}
    </feed>""".encode()


async def _collect(source: ArxivSource) -> list[str]:
    records = [
        record
        async for record in source.fetch_recent(
            since=datetime(2024, 8, 20, tzinfo=UTC),
            until=datetime(2024, 8, 24, tzinfo=UTC),
        )
    ]
    return [record.source_record_id for record in records]


def test_parse_atom_response_normalizes_metadata_and_versions() -> None:
    page = parse_atom_response(_fixture("arxiv_feed.xml"))

    assert page.total_results == 2
    assert page.start_index == 0
    assert page.items_per_page == 2
    first = page.records[0]
    assert first.arxiv_id == "2408.12345"
    assert first.arxiv_version == 2
    assert first.source_record_id == "2408.12345v2"
    assert first.title == "A Synthetic Study of Text Provenance"
    assert first.abstract == ("We test a synthetic provenance method using a controlled benchmark.")
    assert first.authors == ["Ada Example", "Jan Testowy"]
    assert first.categories == ["cs.CL", "cs.AI"]
    assert first.doi == "10.1234/example.001"
    assert first.published_at == datetime(2024, 8, 20, 10, tzinfo=UTC)
    assert first.updated_at == datetime(2024, 8, 22, 12, 30, tzinfo=UTC)
    assert first.published_at != first.updated_at
    assert first.source_url == "https://arxiv.org/abs/2408.12345v2"
    assert first.pdf_url == "https://arxiv.org/pdf/2408.12345v2"


def test_parse_empty_atom_response() -> None:
    page = parse_atom_response(_fixture("arxiv_empty.xml"))

    assert page.records == ()
    assert page.total_results == 0


def test_malformed_optional_metadata_does_not_drop_core_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    page = parse_atom_response(_fixture("arxiv_malformed_optional.xml"))

    assert len(page.records) == 1
    record = page.records[0]
    assert record.doi is None
    assert record.authors == ["Valid Author"]
    assert record.categories == ["cs.IR"]
    assert "malformed optional arXiv DOI" in caplog.text


def test_malformed_xml_is_a_typed_parse_failure() -> None:
    with pytest.raises(SourceParseError):
        parse_atom_response(b"<feed><entry>")


@pytest.mark.parametrize(
    "content",
    [
        b"<html><body>temporarily unavailable</body></html>",
        b'<feed xmlns="http://www.w3.org/2005/Atom" />',
    ],
)
def test_non_arxiv_feed_envelopes_are_typed_parse_failures(content: bytes) -> None:
    with pytest.raises(SourceParseError):
        parse_atom_response(content)


def test_atom_api_error_feed_is_not_ingested() -> None:
    with pytest.raises(SourceRequestError, match="synthetic query is invalid"):
        parse_atom_response(_fixture("arxiv_error.xml"))


@pytest.mark.asyncio
async def test_source_paginates_and_uses_supported_query_shapes() -> None:
    requests: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sort_by = request.url.params["sortBy"]
        start = int(request.url.params["start"])
        requests.append((sort_by, start))
        if sort_by == "submittedDate" and start == 0:
            content = _feed(
                entries=_entry(
                    "2408.10001v1",
                    published="2024-08-21T00:00:00Z",
                    updated="2024-08-21T00:00:00Z",
                ),
                total=2,
                start=0,
                items=1,
            )
        elif sort_by == "submittedDate" and start == 1:
            content = _feed(
                entries=_entry(
                    "2408.10002v1",
                    published="2024-08-22T00:00:00Z",
                    updated="2024-08-22T00:00:00Z",
                ),
                total=2,
                start=1,
                items=1,
            )
        else:
            content = _feed(entries="", total=0, start=0, items=0)
        return httpx.Response(200, content=content, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL", "cs.AI"],
            page_size=1,
            request_delay_seconds=0,
            client=client,
        )
        records = await _collect(source)

    assert records == ["2408.10001v1", "2408.10002v1"]
    assert requests == [
        ("submittedDate", 0),
        ("submittedDate", 1),
        ("lastUpdatedDate", 0),
    ]


@pytest.mark.asyncio
async def test_source_retries_a_transient_error_without_live_network() -> None:
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            content=_feed(entries="", total=0, start=0, items=0),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            page_size=10,
            request_delay_seconds=0,
            max_retries=2,
            client=client,
            sleep=fake_sleep,
        )
        assert await _collect(source) == []

    assert attempts == 3  # one retry plus the separate last-updated scan
    assert delays == [1.0]
    assert source.retry_count == 1


@pytest.mark.asyncio
async def test_source_does_not_retry_a_terminal_query_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            request_delay_seconds=0,
            max_retries=3,
            client=client,
        )
        with pytest.raises(SourceRequestError):
            await _collect(source)

    assert attempts == 1


@pytest.mark.asyncio
async def test_retry_after_above_configured_ceiling_fails_without_retrying_early() -> None:
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "120"}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            request_delay_seconds=0,
            max_retries=3,
            max_retry_after_seconds=60,
            client=client,
            sleep=fake_sleep,
        )
        with pytest.raises(SourceRateLimited) as exc_info:
            await _collect(source)

    assert attempts == 1
    assert delays == []
    assert exc_info.value.retry_after == 120
    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_headerless_rate_limit_uses_conservative_bounded_cooldown() -> None:
    now = 0.0
    starts: list[float] = []
    delays: list[float] = []

    def monotonic() -> float:
        return now

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        delays.append(delay)
        now += delay

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(now)
        return httpx.Response(429, request=request)

    pacer = RequestPacer(3.0, sleep=fake_sleep, monotonic=monotonic)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            max_retries=3,
            max_retry_after_seconds=60,
            client=client,
            sleep=fake_sleep,
            pacer=pacer,
        )
        with pytest.raises(SourceRateLimited) as exc_info:
            await _collect(source)

    assert starts == [0.0, 60.0, 120.0, 180.0]
    assert delays == [60.0, 60.0, 60.0]
    assert source.retry_count == 3
    assert exc_info.value.retry_after is None


@pytest.mark.asyncio
async def test_rate_limit_honors_explicit_retry_after_instead_of_fallback() -> None:
    now = 0.0
    starts: list[float] = []
    delays: list[float] = []

    def monotonic() -> float:
        return now

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        delays.append(delay)
        now += delay

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(now)
        if len(starts) == 1:
            return httpx.Response(429, headers={"Retry-After": "10"}, request=request)
        return httpx.Response(
            200,
            content=_feed(entries="", total=0, start=0, items=0),
            request=request,
        )

    pacer = RequestPacer(3.0, sleep=fake_sleep, monotonic=monotonic)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            max_retries=3,
            max_retry_after_seconds=60,
            client=client,
            sleep=fake_sleep,
            pacer=pacer,
        )
        assert await _collect(source) == []

    assert starts == [0.0, 10.0, 13.0]
    assert delays == [10.0, 3.0]
    assert source.retry_count == 1


@pytest.mark.asyncio
async def test_recent_revision_replaces_seen_submission_version() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["sortBy"] == "submittedDate":
            entry = _entry(
                "2408.10003v1",
                published="2024-08-20T00:00:00Z",
                updated="2024-08-20T00:00:00Z",
            )
        else:
            entry = _entry(
                "2408.10003v2",
                published="2024-08-20T00:00:00Z",
                updated="2024-08-23T00:00:00Z",
            )
        return httpx.Response(
            200,
            content=_feed(entries=entry, total=1, start=0, items=1),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = ArxivSource(
            categories=["cs.CL"],
            request_delay_seconds=0,
            client=client,
        )
        records = await _collect(source)

    assert records == ["2408.10003v1", "2408.10003v2"]


def test_conflicting_versions_inside_atom_entry_are_rejected() -> None:
    entry = _entry(
        "2408.10003v1",
        published="2024-08-20T00:00:00Z",
        updated="2024-08-23T00:00:00Z",
    ).replace(
        "</entry>",
        '<link title="pdf" href="https://arxiv.org/pdf/2408.10003v2" /></entry>',
    )

    with pytest.raises(SourceParseError, match="contradictory version"):
        parse_atom_response(_feed(entries=entry, total=1, start=0, items=1))
