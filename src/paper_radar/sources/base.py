"""Contracts shared by paper-source adapters."""

from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from typing import Protocol

from paper_radar.domain.models import EnrichmentTarget, PaperRecord, ProviderRecordRejection

type ProviderStreamItem = PaperRecord | ProviderRecordRejection


class PaperSource(Protocol):
    """A metadata source that can stream normalized records for a UTC window."""

    name: str

    def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]: ...


class PaperEnricher(Protocol):
    """A provider that enriches canonical papers by exact identifiers."""

    name: str

    def enrich(self, targets: Sequence[EnrichmentTarget]) -> AsyncIterator[ProviderStreamItem]: ...


__all__ = ["PaperEnricher", "PaperSource", "ProviderStreamItem"]
