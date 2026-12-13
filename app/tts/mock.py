"""Offline stand-in for TTS: a short tone per word (so you can hear the rhythm,
the streaming and the barge-in), produced faster than real time like a real
engine, after a simulated time-to-first-byte."""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

import numpy as np

from ..config import Settings
from .base import TTSEngine


class MockTTS(TTSEngine):
    name = "mock"

    def __init__(self, s: Settings):
        self.s = s
        self.sample_rate = s.output_sample_rate

    def _render(self, text: str) -> np.ndarray:
        sr = self.sample_rate
        parts = []
        for i, word in enumerate(text.split()):
            dur = 0.09 + 0.035 * min(len(word), 8)
            t = np.arange(int(sr * dur)) / sr
            f = 180 + 40 * (i % 4)
            env = np.minimum(1.0, np.minimum(t, dur - t) * 40)  # 25 ms fades, no clicks
            parts.append(0.25 * env * np.sin(2 * np.pi * f * t))
            parts.append(np.zeros(int(sr * 0.05)))
        return np.concatenate(parts) if parts else np.zeros(0)

    async def synthesize(self, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        async for text in chunks:
            await asyncio.sleep(self.s.mock_tts_ttfb_ms / 1000.0)
            pcm = (np.clip(self._render(text), -1, 1) * 32767).astype("<i2").tobytes()
            step = int(self.sample_rate * 0.04) * 2  # 40 ms chunks, ~8x real time
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]
                await asyncio.sleep(0.005)
