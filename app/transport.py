"""WebSocket transport: the only component that talks to the browser.

Wire protocol (binary frames carry media, text frames carry JSON):

  browser -> server
    [0x01][seq u32 LE][PCM16 16 kHz mono, 512 samples]   microphone audio, every 32 ms
    [0x02][seq u32 LE][JPEG]                             webcam frame (already downscaled)
    {"type": "text_input" | "ping" | "playback_started" | "playback_ended" |
             "playback_stopped" | "client_metrics", ...}

  server -> browser
    [0x01][flags][2 reserved][turn_id u32 LE][PCM16 mono]  bot speech (8-byte header keeps the PCM
                                                            2-byte aligned for Int16Array);
                                                            flags=1: acknowledgment clip
    {"type": "ready" | "vad" | "transcript" | "turn_start" | "bot_text" | "turn_end" |
             "interrupt" | "metrics" | "vision" | "error" | "pong", ...}

Reading and writing are separate tasks; all writes go through one queue, so
sends never interleave. Audio for a cancelled turn is dropped right here, so an
interrupt overtakes any speech still queued for the old turn.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

from .bus import EventBus
from .events import (
    AudioFrame,
    AudioSent,
    BotAudio,
    BotText,
    ClientMessage,
    ErrorEvent,
    Interrupt,
    MetricsUpdate,
    Pong,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    SpeechStopped,
    StatusUpdate,
    TextInput,
    TranscriptInterim,
    TurnCommitted,
    TurnEnded,
    UserTranscript,
    VideoFrame,
    now_ms,
)

log = logging.getLogger("transport")

KIND_AUDIO = 1
KIND_VIDEO = 2


class WebSocketTransport:
    def __init__(self, ws: WebSocket, bus: EventBus, cancelled_turns: set[int]):
        self.ws = ws
        self.bus = bus
        self.cancelled = cancelled_turns
        self._audio_started: set[tuple[int, str]] = set()
        self.closed = False
        self.audio_frames_in = 0
        self.video_frames_in = 0

    # ---------------------------------------------------------------- input
    async def reader(self) -> None:
        try:
            while True:
                msg = await self.ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is not None:
                    self._on_binary(data)
                elif msg.get("text") is not None:
                    self._on_text(msg["text"])
        except WebSocketDisconnect:
            pass
        finally:
            self.closed = True

    def _on_binary(self, b: bytes) -> None:
        if len(b) < 5:
            return
        kind = b[0]
        seq = int.from_bytes(b[1:5], "little")
        if kind == KIND_AUDIO:
            self.audio_frames_in += 1
            self.bus.publish(AudioFrame(seq=seq, pcm=b[5:]))
        elif kind == KIND_VIDEO:
            self.video_frames_in += 1
            self.bus.publish(VideoFrame(seq=seq, jpeg=b[5:]))

    def _on_text(self, text: str) -> None:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return
        typ = data.get("type")
        if typ == "text_input" and str(data.get("text", "")).strip():
            self.bus.publish(TextInput(text=str(data["text"]).strip()))
        elif typ == "ping":
            self.bus.publish(Pong(data={"type": "pong", "id": data.get("id")}))
        else:
            self.bus.publish(ClientMessage(data=data))

    # --------------------------------------------------------------- output
    async def send_json(self, obj: dict[str, Any]) -> None:
        if not self.closed:
            await self.ws.send_text(json.dumps(obj))

    async def writer(self) -> None:
        sub = self.bus.subscribe(
            BotAudio,
            Interrupt,
            TurnCommitted,
            BotText,
            TurnEnded,
            TranscriptInterim,
            UserTranscript,
            SpeechStarted,
            SpeechPaused,
            SpeechResumed,
            SpeechStopped,
            StatusUpdate,
            MetricsUpdate,
            ErrorEvent,
            Pong,
        )
        try:
            async for ev in sub:
                if self.closed:
                    break
                await self._send_event(ev)
        except (WebSocketDisconnect, RuntimeError) as e:
            log.debug("writer stopped: %s", e)
        finally:
            sub.close()

    async def _send_event(self, ev) -> None:
        if isinstance(ev, BotAudio):
            if ev.turn_id in self.cancelled:
                return  # interrupted: never send stale speech
            flags = 1 if ev.kind == "ack" else 0  # byte 1: 1 = acknowledgment clip, 0 = answer speech
            header = bytes([KIND_AUDIO, flags, 0, 0]) + ev.turn_id.to_bytes(4, "little")
            await self.ws.send_bytes(header + ev.pcm)
            key = (ev.turn_id, ev.kind)
            if key not in self._audio_started:
                self._audio_started.add(key)
                self.bus.publish(AudioSent(turn_id=ev.turn_id, kind=ev.kind, t=now_ms()))
        elif isinstance(ev, Interrupt):
            await self.send_json({"type": "interrupt", "turn_id": ev.turn_id})
        elif isinstance(ev, TurnCommitted):
            await self.send_json(
                {
                    "type": "turn_start",
                    "turn_id": ev.turn_id,
                    "speech_end_seq": ev.speech_end_seq,
                    "user_text": ev.user_text,
                    "speculative": ev.speculative,
                    "frames": ev.n_frames,
                }
            )
        elif isinstance(ev, BotText):
            if ev.turn_id not in self.cancelled:
                await self.send_json({"type": "bot_text", "turn_id": ev.turn_id, "text": ev.text})
        elif isinstance(ev, TurnEnded):
            await self.send_json({"type": "turn_end", "turn_id": ev.turn_id, "interrupted": ev.interrupted, "error": ev.error})
        elif isinstance(ev, TranscriptInterim):
            await self.send_json({"type": "transcript", "text": ev.text, "final": False})
        elif isinstance(ev, UserTranscript):
            await self.send_json({"type": "transcript", "text": ev.text, "final": True})
        elif isinstance(ev, SpeechStarted):
            await self.send_json({"type": "vad", "state": "speaking", "barge_in": ev.barge_in_mode})
        elif isinstance(ev, SpeechPaused):
            await self.send_json({"type": "vad", "state": "paused"})
        elif isinstance(ev, SpeechResumed):
            await self.send_json({"type": "vad", "state": "speaking"})
        elif isinstance(ev, SpeechStopped):
            await self.send_json({"type": "vad", "state": "stopped", "speech_end_seq": ev.last_voiced_seq})
        elif isinstance(ev, (StatusUpdate, MetricsUpdate, Pong)):
            await self.send_json(ev.data)
        elif isinstance(ev, ErrorEvent):
            await self.send_json({"type": "error", "source": ev.source, "message": ev.message})
