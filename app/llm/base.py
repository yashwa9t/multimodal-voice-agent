from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator


class LLMClient(ABC):
    name = "base"

    async def warmup(self) -> None:
        """Open/refresh the network connection so the next request skips the TLS handshake."""

    @abstractmethod
    def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield text deltas as soon as the model produces them."""

    async def close(self) -> None:
        pass
