"""Deepgram streaming speech-to-text over a persistent WebSocket.

Audio is streamed continuously, so by the time the user stops talking most of
the words are already transcribed. On a pause we send `{"type": "Finalize"}`,
which makes Deepgram flush its buffer and return final results immediately
(marked `from_finalize: true`).
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from ..config import Settings
from ..events import now_ms
from .base import ASRSession

log = logging.getLogger("asr.deepgram")


class DeepgramStreamingASR(ASRSession):
    name = "deepgram"

    def __init__(self, s: Settings):
        if not s.deepgram_api_key:
            raise ValueError("ASR_PROVIDER=deepgram needs DEEPGRAM_API_KEY")
        params = {
            "model": s.deepgram_asr_model,
            "language": s.deepgram_asr_language,
            "encoding": "linear16",
            "sample_rate": s.input_sample_rate,
            "channels": 1,
            "interim_results": "true",
            "smart_format": "true",
            "punctuate": "true",
            "endpointing": "false",  # our own VAD decides when a turn ends
        }
        self.url = f"wss://{s.deepgram_host}/v1/listen?{urlencode(params)}"
        self.headers = {"Authorization": f"Token {s.deepgram_api_key}"}
        self._ws = None
        self._runner: asyncio.Task | None = None
        self._closed = False
        self._finals: list[str] = []
        self._interim = ""
        self._finalize_requested_at = 0.0
        self._finalized = asyncio.Event()
        self._last_send = 0.0
        self.connected = asyncio.Event()

    async def start(self) -> None:
        self._runner = asyncio.create_task(self._connect_loop(), name="deepgram-asr")
        try:  # give the first connection a moment so early audio isn't dropped
            await asyncio.wait_for(self.connected.wait(), timeout=5)
        except asyncio.TimeoutError:
            log.warning("Deepgram ASR not connected yet; continuing (audio is dropped until it is)")

    async def _connect_loop(self) -> None:
        backoff = 0.5
        while not self._closed:
            try:
                async with connect(self.url, additional_headers=self.headers, max_size=None, open_timeout=10) as ws:
                    self._ws = ws
                    self.connected.set()
                    backoff = 0.5
                    log.info("Deepgram ASR connected")
                    keepalive = asyncio.create_task(self._keepalive(ws))
                    try:
                        async for raw in ws:
                            self._on_message(raw)
                    finally:
                        keepalive.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Deepgram ASR connection error: %s", e)
            self._ws = None
            self.connected.clear()
            if self._closed:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 8.0)

    async def _keepalive(self, ws) -> None:
        # Deepgram closes idle streams after ~10 s without audio; the browser streams
        # continuously, but keep the socket alive if it ever pauses.
        while True:
            await asyncio.sleep(4)
            if now_ms() - self._last_send > 4000:
                try:
                    await ws.send(json.dumps({"type": "KeepAlive"}))
                except Exception:
                    return

    def _on_message(self, raw) -> None:
        if isinstance(raw, bytes):
            return
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if msg.get("type") != "Results":
            return
        alts = (msg.get("channel") or {}).get("alternatives") or [{}]
        text = (alts[0].get("transcript") or "").strip()
        if msg.get("is_final"):
            if text:
                self._finals.append(text)
            self._interim = ""
        else:
            self._interim = text
        if self.on_interim:
            self.on_interim(self.current_text())
        if msg.get("from_finalize") and self._finalize_requested_at:
            self._finalized.set()

    def current_text(self) -> str:
        parts = self._finals + ([self._interim] if self._interim else [])
        return " ".join(parts).strip()

    async def send_audio(self, pcm: bytes) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(pcm)
            self._last_send = now_ms()
        except Exception:
            pass  # reconnect loop handles it

    def begin_utterance(self) -> None:
        self._finals.clear()
        self._interim = ""

    async def finalize(self, timeout_s: float) -> str:
        ws = self._ws
        if ws is None:
            return self.current_text()
        self._finalized.clear()
        self._finalize_requested_at = now_ms()
        try:
            await ws.send(json.dumps({"type": "Finalize"}))
            # `from_finalize` is not guaranteed (e.g. when little audio was buffered),
            # so fall back to the best transcript we have after the timeout.
            await asyncio.wait_for(self._finalized.wait(), timeout_s)
        except (asyncio.TimeoutError, Exception):
            pass
        return self.current_text()

    async def close(self) -> None:
        self._closed = True
        ws = self._ws
        if ws is not None:
            try:
                await asyncio.wait_for(ws.send(json.dumps({"type": "CloseStream"})), 0.5)
                await asyncio.wait_for(ws.close(), 1.0)
            except Exception:
                pass
        if self._runner:
            self._runner.cancel()
