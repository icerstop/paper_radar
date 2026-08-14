"""Tests for deterministic metadata normalization."""

import pytest

from paper_radar.domain.errors import NormalizationError
from paper_radar.ingestion.normalize import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_semantic_scholar_id,
    normalize_title,
    normalize_whitespace,
    parse_arxiv_id,
    title_fingerprint,
)


@pytest.mark.parametrize(
    ("raw", "base", "version", "versioned"),
    [
        ("2408.12345", "2408.12345", None, "2408.12345"),
        ("arXiv:2408.12345v2", "2408.12345", 2, "2408.12345v2"),
        (
            "https://arxiv.org/abs/2408.12345v12",
            "2408.12345",
            12,
            "2408.12345v12",
        ),
        (
            "https://export.arxiv.org/pdf/2408.12345v3.pdf",
            "2408.12345",
            3,
            "2408.12345v3",
        ),
        ("math.gt/0309136v1", "math.GT/0309136", 1, "math.GT/0309136v1"),
        ("http://arxiv.org/abs/hep-th/9901001v4", "hep-th/9901001", 4, "hep-th/9901001v4"),
    ],
)
def test_parse_arxiv_id_variants(
    raw: str,
    base: str,
    version: int | None,
    versioned: str,
) -> None:
    parsed = parse_arxiv_id(raw)

    assert parsed.base_id == base
    assert parsed.version == version
    assert parsed.versioned_id == versioned
    assert normalize_arxiv_id(raw) == base


@pytest.mark.parametrize(
    "raw",
    [
        "2408.12345v0",
        "2408.12345v01",
        "2413.12345",
        "1412.12345",
        "1501.1234",
        "0703.1234",
        "2408.00000",
        "math.GTX/0309136",
        "math.GT/2409136",
        "https://example.com/abs/2408.12345",
        "https://arxiv.org/search/2408.12345",
        "not-an-arxiv-id",
    ],
)
def test_invalid_arxiv_ids_are_rejected(raw: str) -> None:
    with pytest.raises(NormalizationError):
        parse_arxiv_id(raw)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.1000/XYZ-123", "10.1000/xyz-123"),
        ("doi: 10.48550/arXiv.2408.12345", "10.48550/arxiv.2408.12345"),
        ("https://doi.org/10.1145/1234567.1234568", "10.1145/1234567.1234568"),
        ("http://dx.doi.org/10.1002/(SICI)1234", "10.1002/(sici)1234"),
    ],
)
def test_normalize_doi_variants(raw: str, expected: str) -> None:
    assert normalize_doi(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["10.123/x", "doi:", "https://example.com/10.1000/x", "10.1000/has space"],
)
def test_invalid_dois_are_rejected(raw: str) -> None:
    with pytest.raises(NormalizationError):
        normalize_doi(raw)


def test_title_fingerprint_uses_nfkc_casefold_punctuation_and_whitespace() -> None:
    title = "  \uff28ello\u2014WORLD:  A\u00a0Paper!  "

    assert normalize_title(title) == "hello world a paper"
    assert title_fingerprint(title) == "hello world a paper"
    assert normalize_whitespace(" A\n\tB\u00a0 C ") == "A B C"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("w2741809807", "W2741809807"),
        ("https://openalex.org/W2741809807", "W2741809807"),
        ("https://api.openalex.org/works/W2741809807", "W2741809807"),
    ],
)
def test_normalize_openalex_work_ids(raw: str, expected: str) -> None:
    assert normalize_openalex_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["A123", "W0", "https://example.com/W123", "https://openalex.org/authors/A123"],
)
def test_invalid_openalex_work_ids_are_rejected(raw: str) -> None:
    with pytest.raises(NormalizationError):
        normalize_openalex_id(raw)


def test_normalize_semantic_scholar_paper_id() -> None:
    paper_id = "649DEF34F8BE52C8B66281AF98AE884C09AEF38B"

    assert normalize_semantic_scholar_id(paper_id) == paper_id.casefold()
    assert normalize_semantic_scholar_id(f"SemanticScholar:{paper_id}") == paper_id.casefold()


@pytest.mark.parametrize("raw", ["", "CorpusId:123", "not-a-paper-sha", "a" * 39])
def test_invalid_semantic_scholar_paper_ids_are_rejected(raw: str) -> None:
    with pytest.raises(NormalizationError):
        normalize_semantic_scholar_id(raw)
