"""Wires one browser connection into a pipeline of independent components:

    transport.reader ──► bus ──► VADProcessor ──► bus ──► ASRProcessor ──► bus
                          │                                                  │
                          └──► VisualBuffer (keyframes) ◄── select ──┐       ▼
                                                                  Orchestrator ──► LLM ──► chunker ──► TTS
                          ┌──────────────────────────── bus ◄─────────┘
                          ▼
                 transport.writer ──► browser          MetricsRecorder ──► metrics/*.jsonl

Each box is its own asyncio task that only talks through the event bus.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

from starlette.websockets import WebSocket

from .asr import ASRProcessor, make_asr
from .bus import EventBus
from .config import Settings
from .events import ErrorEvent
from .llm import groq_settings
from .llm.base import LLMClient
from .metrics import MetricsRecorder
from .orchestrator import Orchestrator
from .transport import WebSocketTransport
from .tts.base import TTSEngine
from .vad import VADProcessor, make_vad_model
from .vision import VisualBuffer

log = logging.getLogger("session")


class Session:
    def __init__(self, ws: WebSocket, s: Settings, llm: LLMClient, tts: TTSEngine, ack=None, answer_llm=None):
        self.ack = ack
        self.answer_llm = answer_llm
        self.ws = ws
        self.s = s
        self.llm = llm
        self.tts = tts
        self.id = uuid.uuid4().hex[:8]

    async def run(self) -> None:
        s = self.s
        bus = EventBus()
        cancelled: set[int] = set()
        transport = WebSocketTransport(self.ws, bus, cancelled)
        vad_model = make_vad_model(s)
        use_flux = s.turn_detector == "flux"
        vad = VADProcessor(bus, vad_model, s, emit_turns=not use_flux)
        asr_proc = None  # ASRProcessor, or FluxTurnProcessor (speech-to-text + turn detection in one)
        try:
            if use_flux:
                from .flux import FluxTurnProcessor

                asr_proc = FluxTurnProcessor(bus, s, vad)
            else:
                asr_proc = ASRProcessor(bus, make_asr(s), s)
        except Exception as e:
            log.error("ASR unavailable: %s", e)
            await transport.send_json({"type": "error", "source": "asr", "message": str(e)})
        vision = VisualBuffer(bus, s)
        describer = None
        if s.vision_mode == "describe":
            from .describer import SceneDescriber

            describer = SceneDescriber(s, self.llm)
            vision.listeners.append(describer.on_keyframe)
        orch = Orchestrator(bus, self.llm, self.tts, vision, s, cancelled, ack=self.ack,
                            describer=describer, answer_llm=self.answer_llm)
        metrics = MetricsRecorder(bus, s, self.id)

        components = {"writer": transport.writer(), "vad": vad.run(), "vision": vision.run(), "orchestrator": orch.run(), "metrics": metrics.run()}
        if asr_proc is not None:
            components["asr"] = asr_proc.run()
        tasks = [asyncio.create_task(self._guard(name, coro, bus), name=f"{self.id}-{name}") for name, coro in components.items()]
        await asyncio.sleep(0)  # let the writer subscribe before anything is published

        await transport.send_json(
            {
                "type": "ready",
                "session": self.id,
                "input_sample_rate": s.input_sample_rate,
                "output_sample_rate": self.tts.sample_rate,
                "frame_samples": 512,
                "providers": {
                    "vad": vad_model.name,
                    "asr": "deepgram-flux" if use_flux else s.asr_provider,
                    "vlm": "mock" if s.vlm_provider == "mock" else (f"groq:{groq_settings(s).vlm_model}" if s.vlm_provider == "groq" else f"{self.llm.name}:{s.vlm_model}"),
                    "tts": self.tts.name,
                },
                "turn_taking": {"detector": s.turn_detector, "eager_pause_ms": s.vad_eager_pause_ms, "end_silence_ms": s.vad_end_silence_ms},
                "ack_enabled": bool(self.ack is not None and self.ack.ready),
            }
        )
        log.info("session %s started (vad=%s asr=%s vlm=%s tts=%s)", self.id, vad_model.name, s.asr_provider, s.vlm_provider, s.tts_provider)
        try:
            await transport.reader()
        finally:
            log.info(
                "session %s ended (audio frames=%d, video frames=%d, rejected=%d, out-of-order=%d, audio gaps=%d)",
                self.id, transport.audio_frames_in, transport.video_frames_in,
                transport.rejected, transport.out_of_order, transport.audio_gaps,
            )
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if asr_proc is not None:
                await asr_proc.close()
            if describer is not None:
                await describer.close()
                log.info("session %s: %d keyframes described, %d superseded", self.id, describer.described, describer.superseded)
            metrics.flush()

    @staticmethod
    async def _guard(name: str, coro, bus: EventBus) -> None:
        """Run a component; if it crashes, report it instead of dying silently."""
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("component %s crashed", name)
            bus.publish(ErrorEvent(source=name, message=f"{name} crashed: {e}"))
