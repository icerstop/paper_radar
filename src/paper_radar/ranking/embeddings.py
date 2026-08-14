"""Provider-neutral interface reserved for a future semantic-ranking stage."""

from collections.abc import Sequence
from typing import Protocol


class EmbeddingClient(Protocol):
    """A batch embedding provider without storage or provider assumptions."""

    model_id: str
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one fixed-size vector for every input text."""

        ...


__all__ = ["EmbeddingClient"]
