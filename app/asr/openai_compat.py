"""Batch Whisper-style ASR through any OpenAI-compatible `/audio/transcriptions`
endpoint (Groq, OpenAI, a local faster-whisper server...).

Not streaming: the whole utterance is uploaded when the user pauses, so it is
slower than Deepgram, but it is a useful alternative / comparison point.
"""
from __future__ import annotations

import collections
import logging

import httpx

from ..audio import encode_wav
from ..config import Settings
from .base import ASRSession

log = logging.getLogger("asr.openai")

PREROLL_FRAMES = 12  # ~380 ms of audio before the VAD fired, so the first syllable isn't cut


class OpenAIBatchASR(ASRSession):
    name = "openai"

    def __init__(self, s: Settings):
        if not s.openai_asr_api_key:
            raise ValueError("ASR_PROVIDER=openai needs OPENAI_ASR_API_KEY")
        self.s = s
        self.url = s.openai_asr_base_url.rstrip("/") + "/audio/transcriptions"
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=10.0),
            headers={"Authorization": f"Bearer {s.openai_asr_api_key}"},
            limits=httpx.Limits(keepalive_expiry=300),
        )
        self._ring: collections.deque[bytes] = collections.deque(maxlen=PREROLL_FRAMES)
        self._utt: list[bytes] = []
        self._recording = False

    async def send_audio(self, pcm: bytes) -> None:
        self._ring.append(pcm)
        if self._recording:
            self._utt.append(pcm)

    def begin_utterance(self) -> None:
        self._utt = list(self._ring)
        self._recording = True

    async def finalize(self, timeout_s: float) -> str:
        if not self._utt:
            return ""
        wav = encode_wav(b"".join(self._utt), self.s.input_sample_rate)
        files = {"file": ("utterance.wav", wav, "audio/wav")}
        data = {"model": self.s.openai_asr_model, "response_format": "json", "temperature": "0", "language": "en"}
        r = await self.client.post(self.url, files=files, data=data)
        if r.status_code >= 400:
            raise RuntimeError(f"transcription failed {r.status_code}: {r.text[:300]}")
        return (r.json().get("text") or "").strip()

    async def close(self) -> None:
        await self.client.aclose()
