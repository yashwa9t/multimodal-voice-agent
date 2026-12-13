"""Speech-to-text. `ASRProcessor` is the bus component; providers live in submodules."""
from __future__ import annotations

import asyncio
import logging

from ..bus import EventBus
from ..config import Settings
from ..events import AudioFrame, ErrorEvent, SpeechPaused, SpeechStarted, TranscriptInterim, UserTranscript, now_ms
from .base import ASRSession

log = logging.getLogger("asr")


def make_asr(s: Settings) -> ASRSession:
    if s.asr_provider == "deepgram":
        from .deepgram import DeepgramStreamingASR

        return DeepgramStreamingASR(s)
    if s.asr_provider == "openai":
        from .openai_compat import OpenAIBatchASR

        return OpenAIBatchASR(s)
    if s.asr_provider == "mock":
        from .mock import MockASR

        return MockASR(s)
    raise ValueError(f"unknown ASR_PROVIDER {s.asr_provider!r}")


class ASRProcessor:
    """Streams every audio frame to the ASR provider. When the VAD reports a pause,
    asks the provider to *finalize* (flush) and publishes the user's transcript."""

    def __init__(self, bus: EventBus, asr: ASRSession, s: Settings):
        self.bus = bus
        self.asr = asr
        self.s = s
        self._last_interim = ""
        asr.on_interim = self._on_interim

    def _on_interim(self, text: str) -> None:
        if text and text != self._last_interim:
            self._last_interim = text
            self.bus.publish(TranscriptInterim(text=text))

    async def run(self) -> None:
        try:
            await self.asr.start()
        except Exception as e:
            log.exception("ASR start failed")
            self.bus.publish(ErrorEvent(source="asr", message=f"ASR failed to start: {e}"))
        sub = self.bus.subscribe(AudioFrame, SpeechStarted, SpeechPaused)
        async for ev in sub:
            if isinstance(ev, AudioFrame):
                await self.asr.send_audio(ev.pcm)
            elif isinstance(ev, SpeechStarted):
                self._last_interim = ""
                self.asr.begin_utterance()
            elif isinstance(ev, SpeechPaused):
                asyncio.create_task(self._finalize(ev))  # don't block audio forwarding

    async def _finalize(self, ev: SpeechPaused) -> None:
        t0 = now_ms()
        try:
            text = await self.asr.finalize(self.s.asr_finalize_timeout_ms / 1000.0)
        except Exception as e:
            log.exception("ASR finalize failed")
            self.bus.publish(ErrorEvent(source="asr", message=str(e)))
            text = ""
        self.bus.publish(UserTranscript(utt_id=ev.utt_id, pause_idx=ev.pause_idx, text=text.strip(), asr_ms=now_ms() - t0))

    async def close(self) -> None:
        await self.asr.close()
