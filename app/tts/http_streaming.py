"""Streaming TTS over HTTP: one request per text chunk, audio bytes forwarded as
they arrive (chunked transfer), so playback starts before synthesis finishes.

Chunks are synthesized one after another. The first chunk is short (see
chunker.py), and every later request completes while the previous chunk is
still playing on the client, so playback is gapless.

Why HTTP rather than Deepgram's TTS WebSocket? The WebSocket only synthesizes
on `Flush`, and Flush is rate-limited (20 per minute), which a benchmark of
many back-to-back turns would hit. A warm keep-alive HTTP/2 connection costs
the same single round trip per chunk, has no flush limit, and cancelling a
response on barge-in is trivial.

Two warm connections, not one. A reply that is thrown away (the final transcript
differed from the live one, or the user kept talking) cancels its speech request,
but the service may keep working on it for a moment. A new reply sent on the same
connection can then wait behind it. So each reply takes the connection that is
idle, and a connection that just had a request cancelled is avoided for a short
while. Both connections are kept warm.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import time
from typing import AsyncIterator
from urllib.parse import urlencode

import httpx

from ..audio import WavHeaderStripper
from ..config import Settings
from .base import TTSEngine

log = logging.getLogger("tts")

try:
    import h2  # noqa: F401

    HTTP2 = True
except ImportError:  # pragma: no cover
    HTTP2 = False


class TTSError(RuntimeError):
    pass


POOL_SIZE = 2  # independent warm connections
CANCEL_COOLDOWN_S = 1.5  # avoid a connection this long after a request on it was cancelled


class _HTTPStreamingTTS(TTSEngine):
    warm_url = ""

    def __init__(self, headers: dict[str, str], sample_rate: int, pool_size: int = POOL_SIZE):
        self.sample_rate = sample_rate
        self.clients = [
            httpx.AsyncClient(
                http2=HTTP2,
                timeout=httpx.Timeout(20.0, connect=10.0),
                limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
                headers=headers,
            )
            for _ in range(max(1, pool_size))
        ]
        self.client = self.clients[0]
        self._busy = [0] * len(self.clients)
        self._cooldown_until = [0.0] * len(self.clients)
        self.picks: collections.deque[int] = collections.deque(maxlen=100)  # connection used per reply (diagnostics)

    def _pick(self) -> int:
        """The idle connection, preferring one that hasn't just had a request cancelled."""
        now = time.monotonic()
        return min(range(len(self.clients)), key=lambda i: (self._busy[i], now < self._cooldown_until[i], i))

    def request(self, text: str) -> tuple[str, dict]:
        raise NotImplementedError

    async def warmup(self) -> None:
        if not self.warm_url:
            return

        async def one(c: httpx.AsyncClient) -> None:
            try:
                await c.get(self.warm_url, timeout=5.0)
            except Exception as e:
                log.debug("warmup failed: %s", e)

        await asyncio.gather(*(one(c) for c in self.clients))

    async def synthesize(self, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        i = self._pick()
        self.picks.append(i)
        client = self.clients[i]
        self._busy[i] += 1
        finished = False
        try:
            async for text in chunks:
                text = text.strip()
                if not text:
                    continue
                url, body = self.request(text)
                async with client.stream("POST", url, json=body) as r:
                    if r.status_code >= 400:
                        detail = (await r.aread()).decode("utf-8", "replace")[:500]
                        raise TTSError(f"TTS request failed ({r.status_code}): {detail}")
                    strip = WavHeaderStripper()
                    carry = b""
                    async for data in r.aiter_bytes():
                        data = carry + strip.feed(data)
                        n = len(data) - (len(data) % 2)  # keep whole 16-bit samples
                        carry = data[n:]
                        if n:
                            yield data[:n]
            finished = True
        finally:
            self._busy[i] -= 1
            if not finished:  # cancelled (discarded reply / barge-in) or failed
                self._cooldown_until[i] = time.monotonic() + CANCEL_COOLDOWN_S

    async def close(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self.clients))


class DeepgramTTS(_HTTPStreamingTTS):
    name = "deepgram"

    def __init__(self, s: Settings):
        if not s.deepgram_api_key:
            raise ValueError("TTS_PROVIDER=deepgram needs DEEPGRAM_API_KEY")
        super().__init__({"Authorization": f"Token {s.deepgram_api_key}"}, s.output_sample_rate)
        params = {
            "model": s.deepgram_tts_model,
            "encoding": "linear16",
            "sample_rate": s.output_sample_rate,
            "container": s.deepgram_tts_container,
        }
        self.url = f"https://{s.deepgram_host}/v1/speak?{urlencode(params)}"
        self.warm_url = f"https://{s.deepgram_host}/v1/projects"

    def request(self, text: str) -> tuple[str, dict]:
        return self.url, {"text": text}


class OpenAICompatTTS(_HTTPStreamingTTS):
    """OpenAI `/audio/speech` with response_format=pcm (raw 24 kHz 16-bit mono)."""

    name = "openai"

    def __init__(self, s: Settings):
        if not s.openai_tts_api_key:
            raise ValueError("TTS_PROVIDER=openai needs OPENAI_TTS_API_KEY")
        super().__init__({"Authorization": f"Bearer {s.openai_tts_api_key}"}, 24000)
        base = s.openai_tts_base_url.rstrip("/")
        self.url = f"{base}/audio/speech"
        self.warm_url = f"{base}/models"
        self.model = s.openai_tts_model
        self.voice = s.openai_tts_voice

    def request(self, text: str) -> tuple[str, dict]:
        return self.url, {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm"}
