"""External paper-source adapters."""

from paper_radar.sources.arxiv import ArxivSource
from paper_radar.sources.base import PaperEnricher, PaperSource
from paper_radar.sources.openalex import OpenAlexSource
from paper_radar.sources.semantic_scholar import (
    SemanticScholarEnricher,
    SemanticScholarSource,
)

__all__ = [
    "ArxivSource",
    "OpenAlexSource",
    "PaperEnricher",
    "PaperSource",
    "SemanticScholarEnricher",
    "SemanticScholarSource",
]
