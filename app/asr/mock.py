"""Offline stand-in for ASR. It can't understand words; it reports how long the
user spoke. Lets the whole pipeline (VAD, turn-taking, vision, TTS, barge-in,
metrics) run without any API keys."""
from __future__ import annotations

import asyncio

from ..config import Settings
from .base import ASRSession


class MockASR(ASRSession):
    name = "mock"

    def __init__(self, s: Settings):
        self.s = s
        self._samples = 0
        self._recording = False

    async def send_audio(self, pcm: bytes) -> None:
        if self._recording:
            self._samples += len(pcm) // 2

    def begin_utterance(self) -> None:
        self._samples = 0
        self._recording = True

    async def finalize(self, timeout_s: float) -> str:
        await asyncio.sleep(self.s.mock_asr_latency_ms / 1000.0)
        secs = self._samples / self.s.input_sample_rate
        return f"what can you see (mock transcript of {secs:.1f} seconds of speech)"
