"""Every message that flows through the event bus.

Components never call each other directly; they publish and subscribe to these
events. That keeps ingestion (transport, VAD, ASR, vision), inference
(orchestrator, LLM, TTS) and rendering (transport writer -> browser) decoupled.

All timestamps are server-side milliseconds from `now_ms()` (a monotonic clock).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def now_ms() -> float:
    return time.perf_counter() * 1000.0


@dataclass(kw_only=True, slots=True)
class Event:
    t: float = field(default_factory=now_ms)


# ----------------------------------------------------------------- ingestion
@dataclass(kw_only=True, slots=True)
class AudioFrame(Event):
    seq: int  # client-side sequence number (lets the client measure true end-to-end latency)
    pcm: bytes  # 16-bit little-endian mono PCM at 16 kHz


@dataclass(kw_only=True, slots=True)
class VideoFrame(Event):
    seq: int
    jpeg: bytes


@dataclass(kw_only=True, slots=True)
class TextInput(Event):
    text: str  # typed question (debug / accuracy benchmark)


@dataclass(kw_only=True, slots=True)
class ClientMessage(Event):
    data: dict[str, Any]  # playback / client-metrics reports from the browser


# ----------------------------------------------------------------------- VAD
@dataclass(kw_only=True, slots=True)
class SpeechStarted(Event):
    utt_id: int
    onset_seq: int
    onset_t: float
    barge_in_mode: bool  # detected while the bot was talking


@dataclass(kw_only=True, slots=True)
class SpeechPaused(Event):
    """Short silence: start generating a reply speculatively."""
    utt_id: int
    pause_idx: int
    last_voiced_seq: int
    last_voiced_t: float


@dataclass(kw_only=True, slots=True)
class SpeechResumed(Event):
    """User kept talking after a pause: throw the speculative reply away."""
    utt_id: int


@dataclass(kw_only=True, slots=True)
class SpeechStopped(Event):
    """Silence long enough: the user's turn is over."""
    utt_id: int
    last_voiced_seq: int
    last_voiced_t: float


# ----------------------------------------------------------------------- ASR
@dataclass(kw_only=True, slots=True)
class TranscriptInterim(Event):
    text: str


@dataclass(kw_only=True, slots=True)
class UserTranscript(Event):
    utt_id: int
    pause_idx: int
    text: str
    asr_ms: float


# ---------------------------------------------------------- bot / inference
@dataclass(kw_only=True, slots=True)
class TurnCommitted(Event):
    turn_id: int
    speech_end_seq: int
    user_text: str
    speculative: bool
    n_frames: int
    vision: str = "images"  # images | description (VISION_MODE=describe)


@dataclass(kw_only=True, slots=True)
class BotText(Event):
    turn_id: int
    text: str


@dataclass(kw_only=True, slots=True)
class BotAudio(Event):
    turn_id: int
    pcm: bytes  # 16-bit mono PCM at settings.output_sample_rate
    kind: str = "speech"  # "speech" = the answer, "ack" = instant acknowledgment clip


@dataclass(kw_only=True, slots=True)
class TurnEnded(Event):
    turn_id: int
    interrupted: bool
    error: str | None = None


@dataclass(kw_only=True, slots=True)
class Interrupt(Event):
    turn_id: int


@dataclass(kw_only=True, slots=True)
class BotSpeaking(Event):
    speaking: bool


# ------------------------------------------------------ metrics and status
@dataclass(kw_only=True, slots=True)
class TurnTraceUpdate(Event):
    turn_id: int
    data: dict[str, Any]


@dataclass(kw_only=True, slots=True)
class AudioSent(Event):
    turn_id: int  # first audio byte of this turn left the server
    kind: str = "speech"


@dataclass(kw_only=True, slots=True)
class MetricsUpdate(Event):
    data: dict[str, Any]  # merged per-turn record, forwarded to the browser


@dataclass(kw_only=True, slots=True)
class StatusUpdate(Event):
    data: dict[str, Any]  # e.g. vision statistics, forwarded to the browser


@dataclass(kw_only=True, slots=True)
class ErrorEvent(Event):
    source: str
    message: str


@dataclass(kw_only=True, slots=True)
class Pong(Event):
    data: dict[str, Any]
