"""Deepgram Flux: speech recognition with turn detection built in (TURN_DETECTOR=flux).

Why: a silence timer can't tell "I'm done." from "I'm... thinking". Flux's model
decides end-of-turn from the words and the audio together (~260 ms at default
settings, per Deepgram) and hands over the finished transcript at that moment,
so the separate ASR "finalize" round trip disappears.

Flux's events map one-to-one onto ours:

    Flux TurnInfo.event   ->  our events
    StartOfTurn               SpeechStarted (also a barge-in signal)
    Update                    TranscriptInterim
    EagerEndOfTurn            SpeechPaused + UserTranscript  (start a speculative reply)
    TurnResumed               SpeechResumed                  (throw the speculative reply away)
    EndOfTurn                 SpeechStopped                  (commit; re-generate first if the
                                                              final transcript changed)

The local Silero VAD keeps running in "shadow mode": it no longer ends turns,
but it still timestamps the last voiced frame (for honest TTFAB measurement)
and triggers barge-in within ~100 ms without waiting for the network.
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from .bus import EventBus
from .config import Settings
from .events import (
    AudioFrame,
    ErrorEvent,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    SpeechStopped,
    TranscriptInterim,
    UserTranscript,
    now_ms,
)
from .vad import VADProcessor

log = logging.getLogger("flux")

UTT_BASE = 1_000_000  # Flux utterance ids live in their own range (local VAD ids stay small)


def _norm(text: str) -> str:
    return " ".join("".join(ch.lower() for ch in text if ch.isalnum() or ch.isspace()).split())


class FluxTurnProcessor:
    def __init__(self, bus: EventBus, s: Settings, vad: VADProcessor):
        if not s.deepgram_api_key:
            raise ValueError("TURN_DETECTOR=flux needs DEEPGRAM_API_KEY")
        self.bus = bus
        self.s = s
        self.vad = vad  # read-only: last voiced frame + onset, for timing
        params = {
            "model": s.flux_model,
            "encoding": "linear16",
            "sample_rate": s.input_sample_rate,
            "eot_threshold": s.flux_eot_threshold,
            "eot_timeout_ms": s.flux_eot_timeout_ms,
        }
        if s.flux_eager_eot_threshold > 0:
            params["eager_eot_threshold"] = min(s.flux_eager_eot_threshold, s.flux_eot_threshold)
        base = s.flux_url or f"wss://{s.deepgram_host}/v2/listen"
        self.url = f"{base}?{urlencode(params)}"
        self.headers = {"Authorization": f"Token {s.deepgram_api_key}"}
        self._ws = None
        self._closed = False
        self._runner: asyncio.Task | None = None
        self.connected = asyncio.Event()
        self.utt_id = UTT_BASE
        self.pause_idx = 0
        self.in_turn = False
        self.eager_text: str | None = None
        self.committed_early = False  # flux_commit_on_eager: SpeechStopped already sent at EagerEndOfTurn
        self.last_seq = 0

    # ------------------------------------------------------------- network
    async def run(self) -> None:
        self._runner = asyncio.create_task(self._connect_loop(), name="flux")
        sub = self.bus.subscribe(AudioFrame)
        async for ev in sub:
            self.last_seq = ev.seq
            ws = self._ws
            if ws is not None:
                try:
                    await ws.send(ev.pcm)
                except Exception:
                    pass  # the reconnect loop handles it

    async def _connect_loop(self) -> None:
        backoff = 0.5
        while not self._closed:
            try:
                async with connect(self.url, additional_headers=self.headers, max_size=None, open_timeout=10) as ws:
                    self._ws = ws
                    self.connected.set()
                    backoff = 0.5
                    log.info("Deepgram Flux connected")
                    async for raw in ws:
                        if isinstance(raw, str):
                            try:
                                self.handle_message(json.loads(raw))
                            except Exception:
                                log.exception("bad Flux message")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Flux connection error: %s", e)
                self.bus.publish(ErrorEvent(source="flux", message=f"Flux connection error: {e}"))
            self._ws = None
            self.connected.clear()
            if self._closed:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 8.0)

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

    # --------------------------------------------------------- event mapping
    def _last_voiced(self) -> tuple[int, float]:
        seq, t = self.vad.last_voiced
        if t <= 0:  # local VAD never heard speech (very quiet voice): fall back to "now"
            return self.last_seq, now_ms()
        return seq, t

    def _start_turn(self) -> None:
        self.utt_id += 1
        self.pause_idx = 0
        self.in_turn = True
        self.eager_text = None
        onset_seq, onset_t = self.vad.run_start if self.vad.state == "speaking" else (self.last_seq, now_ms())
        self.bus.publish(SpeechStarted(utt_id=self.utt_id, onset_seq=onset_seq, onset_t=onset_t, barge_in_mode=self.vad.bot_speaking))

    def _pause_with_transcript(self, text: str) -> None:
        self.pause_idx += 1
        seq, t = self._last_voiced()
        self.bus.publish(SpeechPaused(utt_id=self.utt_id, pause_idx=self.pause_idx, last_voiced_seq=seq, last_voiced_t=t))
        self.bus.publish(UserTranscript(utt_id=self.utt_id, pause_idx=self.pause_idx, text=text, asr_ms=0.0))

    def handle_message(self, msg: dict) -> None:
        if msg.get("type") != "TurnInfo":
            if msg.get("type") == "Error":
                self.bus.publish(ErrorEvent(source="flux", message=str(msg)[:300]))
            return
        event = msg.get("event")
        text = (msg.get("transcript") or "").strip()
        if event == "StartOfTurn":
            self._start_turn()
        elif event == "Update":
            # Real Flux sends an Update every ~250 ms even in silence (empty transcript), before
            # StartOfTurn and after EndOfTurn. An Update must never open a turn: a fake "speech
            # started" right after EndOfTurn would barge in on (cancel) the reply we just started.
            if self.in_turn and text:
                self.bus.publish(TranscriptInterim(text=text))
        elif event == "EagerEndOfTurn":
            if not self.in_turn:
                self._start_turn()
            self.eager_text = text
            self._pause_with_transcript(text)
            if self.s.flux_commit_on_eager and not self.committed_early:
                # Speak now instead of waiting for EndOfTurn. If the user turns out not to be
                # finished, TurnResumed below interrupts the reply like a barge-in.
                self.committed_early = True
                seq, t = self._last_voiced()
                self.bus.publish(SpeechStopped(utt_id=self.utt_id, last_voiced_seq=seq, last_voiced_t=t))
        elif event == "TurnResumed":
            if self.in_turn and self.committed_early:
                # we already answered at EagerEndOfTurn: treat the user's continuation as a new
                # utterance (the orchestrator interrupts the early reply, like a barge-in)
                self.committed_early = False
                self._start_turn()
            elif self.in_turn:
                self.eager_text = None
                self.bus.publish(SpeechResumed(utt_id=self.utt_id))
        elif event == "EndOfTurn":
            if not self.in_turn:
                self._start_turn()
            if self.committed_early:
                self.committed_early = False
                self.in_turn = False
                same = self.eager_text is not None and _norm(self.eager_text) == _norm(text)
                self.eager_text = None
                if not same and text:  # the final words differ from what we answered: answer again
                    self._start_turn()
                    self._pause_with_transcript(text)
                    seq, t = self._last_voiced()
                    self.bus.publish(SpeechStopped(utt_id=self.utt_id, last_voiced_seq=seq, last_voiced_t=t))
                    self.in_turn = False
                return
            if self.eager_text is None or _norm(self.eager_text) != _norm(text):
                # no speculative reply yet, or its transcript is outdated: (re)start from the final words
                self._pause_with_transcript(text)
            seq, t = self._last_voiced()
            self.bus.publish(SpeechStopped(utt_id=self.utt_id, last_voiced_seq=seq, last_voiced_t=t))
            self.in_turn = False
            self.eager_text = None
