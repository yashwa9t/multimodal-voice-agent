from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator


class TTSEngine(ABC):
    name = "base"
    sample_rate = 24000

    async def warmup(self) -> None:
        """Open/refresh the network connection so the next request is fast."""

    @abstractmethod
    def synthesize(self, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        """Consume text chunks as they arrive, yield 16-bit mono PCM as soon as it exists.
        Cancelling the consumer must stop synthesis immediately (barge-in)."""

    async def close(self) -> None:
        pass
