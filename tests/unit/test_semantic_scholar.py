from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from paper_radar.domain.errors import SourceParseError, SourceRateLimited
from paper_radar.domain.models import EnrichmentTarget
from paper_radar.sources.semantic_scholar import (
    SEMANTIC_SCHOLAR_FIELDS,
    SemanticScholarEnricher,
    parse_semantic_scholar_paper,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"
PAPER_ID = "a" * 40


def _fixture() -> list[object]:
    return json.loads((FIXTURES / "semantic_scholar_batch.json").read_text(encoding="utf-8"))


def _fixture_paper() -> dict[str, object]:
    paper = _fixture()[0]
    assert isinstance(paper, dict)
    return paper


def test_parse_semantic_scholar_enrichment_preserves_sparse_metadata() -> None:
    record = parse_semantic_scholar_paper(_fixture_paper())

    assert record.semantic_scholar_id == PAPER_ID
    assert record.arxiv_id == "2408.12345"
    assert record.doi == "10.1234/example.001"
    assert record.acl_id == "2024.synthetic-1"
    assert record.external_ids["corpus_id"] == "987654321"
    assert record.published_at == datetime(2024, 8, 22, tzinfo=UTC)
    assert record.authors == ["Ada Example", "Jan Testowy"]
    assert record.topics == ["Computer Science", "Linguistics"]
    assert record.citation_count == 19
    assert record.influential_citation_count == 4
    assert record.reference_count == 42
    assert record.is_open_access is True
    assert record.full_text_available is True
    assert record.source_metadata["year"] == 2024


def test_semantic_scholar_preserves_unrecognized_external_ids_as_provenance() -> None:
    paper = _fixture_paper()
    external_ids = paper["externalIds"]
    assert isinstance(external_ids, dict)
    external_ids["DBLP"] = "conf/example/Example2026"
    external_ids["Medline"] = 12345678

    record = parse_semantic_scholar_paper(paper)

    assert "dblp" not in record.external_ids
    assert record.source_metadata["external_ids"] == external_ids


def test_semantic_scholar_nullable_fields_are_supported() -> None:
    paper = _fixture_paper()
    for field_name in (
        "abstract",
        "publicationDate",
        "venue",
        "publicationTypes",
        "citationCount",
        "influentialCitationCount",
        "referenceCount",
        "isOpenAccess",
        "openAccessPdf",
        "fieldsOfStudy",
        "s2FieldsOfStudy",
    ):
        paper[field_name] = None

    record = parse_semantic_scholar_paper(paper)

    assert record.abstract is None
    assert record.published_at is None
    assert record.venue is None
    assert record.topics == []
    assert record.citation_count is None
    assert record.pdf_url is None


@pytest.mark.asyncio
async def test_semantic_scholar_batches_exact_ids_and_sets_target() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_fixture(), request=request)

    target = EnrichmentTarget(
        canonical_id="paper-1",
        arxiv_id="2408.12345",
        doi="10.1234/example.001",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(
            request_delay_seconds=0,
            client=client,
        )
        records = [record async for record in source.enrich([target])]

    assert len(records) == 1
    assert records[0].canonical_id == "paper-1"
    request_body = json.loads(requests[0].content)
    assert request_body == {"ids": ["ARXIV:2408.12345"]}
    fields = requests[0].url.params["fields"].split(",")
    assert fields == list(SEMANTIC_SCHOLAR_FIELDS)
    assert "embedding" not in fields
    assert "tldr" not in fields


@pytest.mark.asyncio
async def test_semantic_scholar_null_batch_entry_is_a_valid_miss() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[None], request=request)

    target = EnrichmentTarget(canonical_id="paper-1", doi="10.1234/not-found")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(request_delay_seconds=0, client=client)
        records = [record async for record in source.enrich([target])]

    assert records == []


@pytest.mark.asyncio
async def test_semantic_scholar_verifies_external_id_instead_of_trusting_position() -> None:
    paper = _fixture_paper()
    paper["externalIds"] = {"DOI": "10.9999/unrelated"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[paper], request=request)

    target = EnrichmentTarget(canonical_id="paper-1", doi="10.1234/example.001")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(request_delay_seconds=0, client=client)
        with pytest.raises(SourceParseError, match="mismatched DOI"):
            _ = [record async for record in source.enrich([target])]


@pytest.mark.asyncio
async def test_semantic_scholar_emits_cross_target_duplicate_for_reconciliation() -> None:
    arxiv_payload = _fixture_paper()
    arxiv_payload["externalIds"] = {"ArXiv": "2408.12345"}
    doi_payload = _fixture_paper()
    doi_payload["externalIds"] = {"DOI": "10.1234/example.001"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[arxiv_payload, doi_payload], request=request)

    targets = [
        EnrichmentTarget(canonical_id="paper-arxiv", arxiv_id="2408.12345"),
        EnrichmentTarget(canonical_id="paper-doi", doi="10.1234/example.001"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(request_delay_seconds=0, client=client)
        records = [record async for record in source.enrich(targets)]

    assert [record.canonical_id for record in records] == ["paper-arxiv", "paper-doi"]
    assert records[0].semantic_scholar_id == records[1].semantic_scholar_id


@pytest.mark.asyncio
async def test_semantic_scholar_rejects_non_list_and_wrong_length_batches() -> None:
    responses: list[object] = [{"data": []}, []]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0), request=request)

    target = EnrichmentTarget(canonical_id="paper-1", doi="10.1234/example.001")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(request_delay_seconds=0, client=client)
        with pytest.raises(SourceParseError, match="array"):
            _ = [record async for record in source.enrich([target])]
        with pytest.raises(SourceParseError, match="length"):
            _ = [record async for record in source.enrich([target])]


@pytest.mark.asyncio
async def test_semantic_scholar_retries_transient_failure_and_counts_retry() -> None:
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, json=_fixture(), request=request)

    target = EnrichmentTarget(canonical_id="paper-1", arxiv_id="2408.12345")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(
            request_delay_seconds=0,
            max_retries=2,
            client=client,
            sleep=fake_sleep,
        )
        records = [record async for record in source.enrich([target])]
        assert len(records) == 1
        assert source.retry_count == 1

    assert attempts == 2
    assert delays == [1.0]


@pytest.mark.asyncio
async def test_semantic_scholar_rate_limit_respects_retry_after_ceiling() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "90"}, request=request)

    target = EnrichmentTarget(canonical_id="paper-1", arxiv_id="2408.12345")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = SemanticScholarEnricher(
            request_delay_seconds=0,
            max_retry_after_seconds=60,
            client=client,
        )
        with pytest.raises(SourceRateLimited) as exc_info:
            _ = [record async for record in source.enrich([target])]

    assert attempts == 1
    assert exc_info.value.retry_after == 90
