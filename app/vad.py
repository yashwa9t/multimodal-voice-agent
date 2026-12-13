"""Phase 1 — Voice Activity Detection.

Two parts:
  * a *model* that turns 32 ms of audio (512 samples @ 16 kHz) into a speech
    probability: Silero VAD (ONNX, ~0.3 ms per frame on CPU) or a simple energy
    detector used as a fallback and in tests;
  * a *state machine* (VADProcessor) that turns per-frame probabilities into
    conversation events: SpeechStarted -> SpeechPaused -> (SpeechResumed) ->
    SpeechStopped.

Why two silence thresholds?  `vad_eager_pause_ms` (short) lets the orchestrator
start generating a reply *speculatively* while we are still waiting to be sure
the user is done (`vad_end_silence_ms`, longer). If the user keeps talking the
speculative reply is thrown away; if not, it is already well under way.
"""
from __future__ import annotations

import logging
import math
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import pcm16_to_float32
from .bus import EventBus
from .config import Settings
from .events import AudioFrame, BotSpeaking, SpeechPaused, SpeechResumed, SpeechStarted, SpeechStopped

log = logging.getLogger("vad")

FRAME_SAMPLES = 512  # 32 ms @ 16 kHz, the window size Silero expects
FRAME_MS = 32.0


class VADModel(Protocol):
    name: str

    def __call__(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroVAD:
    """Silero VAD v5/v6 ONNX model, run directly with onnxruntime (no PyTorch needed)."""

    name = "silero"
    CONTEXT = 64  # samples of the previous window the model expects in front of each window

    def __init__(self, model_path: str | Path, sample_rate: int = 16000):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self.CONTEXT :]
        return float(out[0][0])


class EnergyVAD:
    """Loudness-based detector. Crude (any loud noise counts as speech) but dependency-free;
    used for tests and as a fallback when the Silero model can't be loaded."""

    name = "energy"

    def __init__(self, threshold_db: float = -38.0):
        self.threshold_db = threshold_db

    def reset(self) -> None:
        pass

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-9)
        db = 20.0 * math.log10(rms)
        return 1.0 / (1.0 + math.exp(-(db - self.threshold_db) / 2.0))  # soft step around the threshold


def find_silero_model(configured: str) -> Path | None:
    candidates = [Path(configured), Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"]
    spec = find_spec("silero_vad")  # the pip package ships the ONNX file too (don't import it: needs torch)
    if spec and spec.origin:
        candidates.append(Path(spec.origin).parent / "data" / "silero_vad.onnx")
    for c in candidates:
        if c.is_file():
            return c
    return None


def make_vad_model(s: Settings) -> VADModel:
    if s.vad_provider == "silero":
        path = find_silero_model(s.silero_model_path)
        if path:
            try:
                return SileroVAD(path, s.input_sample_rate)
            except Exception as e:  # pragma: no cover - depends on the machine
                log.error("could not load Silero VAD (%s), falling back to energy VAD", e)
        else:
            log.error("silero_vad.onnx not found (looked for %s); falling back to energy VAD", s.silero_model_path)
    return EnergyVAD(s.energy_vad_threshold_db)


class VADProcessor:
    """Consumes AudioFrame events, publishes speech events."""

    def __init__(self, bus: EventBus, model: VADModel, s: Settings, emit_turns: bool = True):
        # emit_turns=False ("shadow mode", used with Deepgram Flux): keep tracking speech for timing
        # and barge-in, but leave turn starts/ends to the other detector.
        self.emit_turns = emit_turns
        self.bus = bus
        self.model = model
        self.s = s
        self.state = "silent"
        self.utt_id = 0
        self.pause_idx = 0
        self.speech_run = 0
        self.run_start: tuple[int, float] = (0, 0.0)
        self.silence_run = 0
        self.resume_run = 0
        self.paused = False
        self.last_voiced: tuple[int, float] = (0, 0.0)
        self.bot_speaking = False
        self.last_prob = 0.0
        self._residual = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ loop
    async def run(self) -> None:
        sub = self.bus.subscribe(AudioFrame, BotSpeaking)
        async for ev in sub:
            if isinstance(ev, BotSpeaking):
                self.bot_speaking = ev.speaking
            else:
                self.process(ev)

    def process(self, ev: AudioFrame) -> None:
        x = pcm16_to_float32(ev.pcm)
        if len(x) == FRAME_SAMPLES and len(self._residual) == 0:
            self.step(self.model(x), ev.seq, ev.t)
            return
        # Re-chunk frames of any size into 512-sample windows.
        x = np.concatenate([self._residual, x])
        while len(x) >= FRAME_SAMPLES:
            self.step(self.model(x[:FRAME_SAMPLES]), ev.seq, ev.t)
            x = x[FRAME_SAMPLES:]
        self._residual = x

    # --------------------------------------------------------- state machine
    def step(self, p: float, seq: int, t: float) -> None:
        self.last_prob = p
        s = self.s
        if self.state == "silent":
            start_thr = s.barge_in_threshold if self.bot_speaking else s.vad_threshold
            min_ms = s.barge_in_min_speech_ms if self.bot_speaking else s.vad_min_speech_ms
            if p >= start_thr:
                if self.speech_run == 0:
                    self.run_start = (seq, t)
                self.speech_run += 1
                if self.speech_run * FRAME_MS >= min_ms:
                    self._start_speech(seq, t)
            else:
                self.speech_run = 0
            return

        # state == "speaking"
        eager_ms = s.vad_eager_pause_ms if 0 < s.vad_eager_pause_ms < s.vad_end_silence_ms else s.vad_end_silence_ms
        if self.paused:
            # Once paused, only confident speech counts as the user resuming.
            if p >= s.vad_threshold:
                self.resume_run += 1
                if self.resume_run >= 2:  # 64 ms of real speech
                    self.paused = False
                    self.silence_run = 0
                    self.resume_run = 0
                    self.last_voiced = (seq, t)
                    if self.emit_turns:
                        self.bus.publish(SpeechResumed(utt_id=self.utt_id))
                return
            self.resume_run = 0
            self.silence_run += 1
        elif p >= s.vad_neg_threshold:
            self.silence_run = 0
            self.last_voiced = (seq, t)
            return
        else:
            self.silence_run += 1

        silence_ms = self.silence_run * FRAME_MS
        if not self.paused and silence_ms >= eager_ms:
            self.paused = True
            self.pause_idx += 1
            if self.emit_turns:
                self.bus.publish(
                    SpeechPaused(
                        utt_id=self.utt_id,
                        pause_idx=self.pause_idx,
                        last_voiced_seq=self.last_voiced[0],
                        last_voiced_t=self.last_voiced[1],
                    )
                )
        if silence_ms >= s.vad_end_silence_ms:
            if self.emit_turns:
                self.bus.publish(
                    SpeechStopped(utt_id=self.utt_id, last_voiced_seq=self.last_voiced[0], last_voiced_t=self.last_voiced[1])
                )
            self.state = "silent"
            self.speech_run = 0
            self.paused = False

    def _start_speech(self, seq: int, t: float) -> None:
        self.state = "speaking"
        self.utt_id += 1
        self.pause_idx = 0
        self.silence_run = 0
        self.resume_run = 0
        self.paused = False
        self.last_voiced = (seq, t)
        if not self.emit_turns and not self.bot_speaking:
            return  # shadow mode: only barge-in starts are ours to report
        self.bus.publish(
            SpeechStarted(
                utt_id=self.utt_id,
                onset_seq=self.run_start[0],
                onset_t=self.run_start[1],
                barge_in_mode=self.bot_speaking,
            )
        )
