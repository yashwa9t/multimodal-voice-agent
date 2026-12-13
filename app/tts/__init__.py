"""Text-to-speech engines (streaming PCM out)."""
from __future__ import annotations

from ..config import Settings
from .base import TTSEngine


def make_tts(s: Settings) -> TTSEngine:
    if s.tts_provider in ("deepgram", "openai"):
        from .http_streaming import DeepgramTTS, OpenAICompatTTS

        return DeepgramTTS(s) if s.tts_provider == "deepgram" else OpenAICompatTTS(s)
    if s.tts_provider == "mock":
        from .mock import MockTTS

        return MockTTS(s)
    raise ValueError(f"unknown TTS_PROVIDER {s.tts_provider!r}")
