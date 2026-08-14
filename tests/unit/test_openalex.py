from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from paper_radar.domain.errors import SourceParseError, SourceRateLimited
from paper_radar.domain.models import EnrichmentTarget
from paper_radar.sources.openalex import (
    OPENALEX_WORK_FIELDS,
    OpenAlexSource,
    parse_openalex_work,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _fixture() -> dict[str, object]:
    return json.loads((FIXTURES / "openalex_work.json").read_text(encoding="utf-8"))


def _fixture_work() -> dict[str, object]:
    payload = _fixture()
    results = payload["results"]
    assert isinstance(results, list)
    work = results[0]
    assert isinstance(work, dict)
    return work


async def _recent(source: OpenAlexSource) -> list[str]:
    return [
        record.source_record_id
        async for record in source.fetch_recent(
            since=datetime(2024, 8, 20, tzinfo=UTC),
            until=datetime(2024, 8, 24, tzinfo=UTC),
        )
    ]


def test_parse_openalex_work_preserves_topics_oa_and_provenance() -> None:
    record = parse_openalex_work(_fixture_work())

    assert record.openalex_id == "W1234567890"
    assert record.doi == "10.1234/example.001"
    assert record.arxiv_id == "2408.12345"
    assert record.arxiv_version == 2
    assert record.abstract == "We verify authorship robustly."
    assert record.authors == ["Ada Example", "Jan Testowy"]
    assert record.published_at == datetime(2024, 8, 22, tzinfo=UTC)
    assert record.updated_at is None
    assert record.provider_updated_at == datetime(2026, 8, 12, 9, 30, tzinfo=UTC)
    assert record.venue == "Transactions on Synthetic Research"
    assert record.topics == ["Authorship Attribution", "Natural Language Processing"]
    assert record.is_open_access is True
    assert record.open_access_status == "green"
    assert record.full_text_available is True
    assert record.citation_count == 17
    assert record.reference_count == 42
    assert record.pdf_url == "https://arxiv.org/pdf/2408.12345"
    assert record.external_ids["openalex"] == "W1234567890"
    assert "open_access" in record.source_metadata
    assert record.source_metadata["ids"] == _fixture_work()["ids"]
    assert record.source_metadata["topics"] == _fixture_work()["topics"]
    assert record.source_metadata["locations"] == _fixture_work()["locations"]
    assert record.source_metadata["content_urls"] == {
        "pdf": "https://content.openalex.org/works/W1234567890.pdf",
        "grobid_xml": None,
    }


def test_openalex_nullable_abstract_and_doi_are_supported() -> None:
    work = _fixture_work()
    work["abstract_inverted_index"] = None
    work["doi"] = None
    work["ids"] = {"openalex": work["id"]}

    record = parse_openalex_work(work)

    assert record.abstract is None
    assert record.doi is None


def test_openalex_has_content_object_is_used_when_has_fulltext_is_missing() -> None:
    work = _fixture_work()
    work["has_fulltext"] = None
    work["has_content"] = {"pdf": False, "grobid_xml": True}

    record = parse_openalex_work(work)

    assert record.full_text_available is True


def test_openalex_deprecated_concepts_are_requested_and_preserved_as_provenance() -> None:
    work = _fixture_work()
    concepts = [{"id": "https://openalex.org/C41008148", "display_name": "NLP"}]
    work["concepts"] = concepts

    record = parse_openalex_work(work)

    assert "concepts" in OPENALEX_WORK_FIELDS
    assert record.source_metadata["concepts"] == concepts
    assert record.topics == ["Authorship Attribution", "Natural Language Processing"]


def test_openalex_contradictory_identifier_mapping_is_rejected() -> None:
    work = _fixture_work()
    work["ids"] = {"doi": "https://doi.org/10.9999/unrelated"}

    with pytest.raises(SourceParseError, match="contradictory DOI"):
        parse_openalex_work(work)


@pytest.mark.asyncio
async def test_openalex_discovery_paginates_and_applies_half_open_window() -> None:
    requests: list[httpx.Request] = []
    first = _fixture()
    first_meta = first["meta"]
    assert isinstance(first_meta, dict)
    first_meta["next_cursor"] = "next-page"
    second_work = copy.deepcopy(_fixture_work())
    second_work["id"] = "https://openalex.org/W1234567891"
    second_work["ids"] = {"openalex": "https://openalex.org/W1234567891"}
    second_work["doi"] = None
    second_work["publication_date"] = "2024-08-24"
    second = {"meta": {"next_cursor": None}, "results": [second_work]}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = first if request.url.params["cursor"] == "*" else second
        return httpx.Response(200, json=payload, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["authorship verification", "stylometry"],
            page_size=25,
            request_delay_seconds=0,
            client=client,
        )
        records = await _recent(source)

    assert records == ["W1234567890"]
    assert [request.url.params["cursor"] for request in requests] == ["*", "next-page"]
    assert requests[0].url.params["corpus"] == "core"
    assert requests[0].url.params["per_page"] == "25"
    assert "authorship verification" in requests[0].url.params["search"]
    assert "stylometry" in requests[0].url.params["search"]
    assert requests[0].url.params["sort"] == "publication_date:desc"


@pytest.mark.asyncio
async def test_openalex_enrichment_uses_exact_doi_and_assigns_canonical_id() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_fixture(), request=request)

    target = EnrichmentTarget(canonical_id="paper-1", doi="10.1234/example.001")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["stylometry"],
            request_delay_seconds=0,
            client=client,
        )
        records = [record async for record in source.enrich([target])]

    assert len(records) == 1
    assert records[0].canonical_id == "paper-1"
    assert requests[0].url.params["filter"] == "doi:10.1234/example.001"


@pytest.mark.asyncio
async def test_openalex_retries_transient_failures_and_counts_retries() -> None:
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
            json={"meta": {"next_cursor": None}, "results": []},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["stylometry"],
            request_delay_seconds=0,
            max_retries=2,
            client=client,
            sleep=fake_sleep,
        )
        assert await _recent(source) == []
        assert source.retry_count == 1

    assert attempts == 2
    assert delays == [1.0]


@pytest.mark.asyncio
async def test_openalex_rate_limit_above_ceiling_is_typed_and_not_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "120"}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["stylometry"],
            request_delay_seconds=0,
            max_retry_after_seconds=60,
            client=client,
        )
        with pytest.raises(SourceRateLimited) as exc_info:
            await _recent(source)

    assert attempts == 1
    assert exc_info.value.retry_after == 120
    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_openalex_malformed_envelope_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"meta": {}, "results": "invalid"}, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(search_terms=["stylometry"], request_delay_seconds=0, client=client)
        with pytest.raises(SourceParseError, match="results"):
            await _recent(source)


@pytest.mark.asyncio
async def test_openalex_uses_documented_api_key_query_parameter() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"meta": {"next_cursor": None}, "results": []},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["stylometry"],
            api_key="secret-key",
            request_delay_seconds=0,
            client=client,
        )
        assert await _recent(source) == []

    assert requests[0].url.params["api_key"] == "secret-key"
    assert "Authorization" not in requests[0].headers


@pytest.mark.asyncio
async def test_openalex_page_limit_fails_transparently_after_committable_results() -> None:
    payload = _fixture()
    meta = payload["meta"]
    assert isinstance(meta, dict)
    meta["next_cursor"] = "more-results"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = OpenAlexSource(
            search_terms=["stylometry"],
            max_pages_per_query=1,
            request_delay_seconds=0,
            client=client,
        )
        with pytest.raises(SourceParseError, match="exceeded 1 pages"):
            await _recent(source)

    assert len(requests) == 1
