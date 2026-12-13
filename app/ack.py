"""Instant acknowledgment ("Hmm.", "Okay.") to cut *perceived* latency.

Research context: a 2026 external study found a speech-to-speech agent was heard
~470 ms sooner than a cascade mainly because it opened with a filler, and
user studies find natural fillers make waiting feel shorter (overused, they
can make an agent seem less intelligent). So this is OFF by default and, when
on, it is measured separately: `first_sound` (any audio) vs `ttfab` (the
first audio of the real answer). Never report one as the other.

The clips are synthesized ONCE at startup with the configured TTS voice (so
they sound like the bot), trimmed of silence, and kept in memory: playing one
costs no network call at all.
"""
from __future__ import annotations

import logging

import numpy as np

from .config import Settings
from .tts.base import TTSEngine

log = logging.getLogger("ack")

MAX_CLIP_MS = 700.0


def trim_silence(pcm: bytes, sample_rate: int, threshold: float = 0.02) -> bytes:
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) == 0:
        return pcm
    loud = np.flatnonzero(np.abs(x) > threshold)
    if len(loud) == 0:
        return b""
    start = max(0, loud[0] - int(0.01 * sample_rate))
    end = min(len(x), loud[-1] + int(0.04 * sample_rate))
    end = min(end, start + int(MAX_CLIP_MS / 1000 * sample_rate))
    y = x[start:end].copy()
    fade = min(len(y), int(0.01 * sample_rate))  # 10 ms fades: no clicks
    if fade:
        y[:fade] *= np.linspace(0, 1, fade)
        y[-fade:] *= np.linspace(1, 0, fade)
    return (y * 32767).astype("<i2").tobytes()


class AckLibrary:
    def __init__(self, s: Settings, tts: TTSEngine):
        self.phrases = [p.strip() for p in s.ack_phrases.split("|") if p.strip()]
        self.tts = tts
        self.clips: list[bytes] = []
        self._next = 0

    @property
    def ready(self) -> bool:
        return bool(self.clips)

    async def prepare(self) -> None:
        for phrase in self.phrases:
            try:

                async def one(p=phrase):
                    yield p

                pcm = b"".join([c async for c in self.tts.synthesize(one())])
                clip = trim_silence(pcm, self.tts.sample_rate)
                if clip:
                    self.clips.append(clip)
            except Exception as e:  # never block the app on this optional feature
                log.warning("could not synthesize acknowledgment %r: %s", phrase, e)
        log.info("acknowledgment clips ready: %d", len(self.clips))

    def pick(self) -> bytes:
        if not self.clips:
            return b""
        clip = self.clips[self._next % len(self.clips)]  # rotate so it doesn't sound robotic
        self._next += 1
        return clip
