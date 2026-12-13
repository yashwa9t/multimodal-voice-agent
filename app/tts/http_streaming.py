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
"""
from __future__ import annotations

import logging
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


class _HTTPStreamingTTS(TTSEngine):
    warm_url = ""

    def __init__(self, headers: dict[str, str], sample_rate: int):
        self.sample_rate = sample_rate
        self.client = httpx.AsyncClient(
            http2=HTTP2,
            timeout=httpx.Timeout(20.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            headers=headers,
        )

    def request(self, text: str) -> tuple[str, dict]:
        raise NotImplementedError

    async def warmup(self) -> None:
        if not self.warm_url:
            return
        try:
            await self.client.get(self.warm_url, timeout=5.0)
        except Exception as e:
            log.debug("warmup failed: %s", e)

    async def synthesize(self, chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
        async for text in chunks:
            text = text.strip()
            if not text:
                continue
            url, body = self.request(text)
            async with self.client.stream("POST", url, json=body) as r:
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

    async def close(self) -> None:
        await self.client.aclose()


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
