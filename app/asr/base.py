from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable


class ASRSession(ABC):
    """One speech-to-text session per client connection.

    Contract:
      * `send_audio()` is called for *every* 32 ms mic frame (16 kHz PCM16);
      * `begin_utterance()` when the VAD detects the start of a new utterance;
      * `finalize()` when the VAD detects a pause: return everything said since
        `begin_utterance()` as quickly as possible.
    """

    name = "base"
    on_interim: Callable[[str], None] | None = None

    async def start(self) -> None:  # open connections etc.
        pass

    @abstractmethod
    async def send_audio(self, pcm: bytes) -> None: ...

    @abstractmethod
    def begin_utterance(self) -> None: ...

    @abstractmethod
    async def finalize(self, timeout_s: float) -> str: ...

    async def close(self) -> None:
        pass
