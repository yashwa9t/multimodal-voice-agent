"""Profiling: merges timestamps from the orchestrator (server clock), the
transport (when the first audio byte actually left) and the browser
(user-perceived latency on the client's own clock) into one record per turn.

Records are appended to metrics/session-<id>.jsonl and aggregated (p50/p90/p95)
for GET /api/metrics.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .bus import EventBus
from .config import Settings
from .events import AudioSent, ClientMessage, MetricsUpdate, TurnEnded, TurnTraceUpdate

log = logging.getLogger("metrics")

SUMMARY_KEYS = [
    "client_e2e_ttfab_ms",
    "client_e2e_first_sound_ms",
    "first_sound_server_ms",
    "ttfab_server_ms",
    "ttfab_after_endpoint_ms",
    "vad_endpoint_ms",
    "asr_finalize_ms",
    "llm_ttft_ms",
    "first_chunk_ms",
    "tts_ttfb_ms",
    "speculative_head_start_ms",
    "barge_detect_ms",
    "barge_cancel_ms",
    "barge_client_ack_ms",
    "client_stop_ms",
]


def _diff(r: dict, a: str, b: str) -> float | None:
    if r.get(a) is None or r.get(b) is None:
        return None
    return round(r[a] - r[b], 1)


def _first_sound(r: dict) -> float | None:
    ts = [r[k] for k in ("t_ack_sent", "t_audio_sent") if r.get(k) is not None]
    if not ts or r.get("t_last_voiced") is None:
        return None
    return round(min(ts) - r["t_last_voiced"], 1)


def derive(r: dict) -> dict[str, Any]:
    """Latency breakdown (ms) from raw timestamps."""
    d = {
        # user stopped speaking -> first audio byte leaves the server
        "ttfab_server_ms": _diff(r, "t_audio_sent", "t_last_voiced"),
        # end-of-turn confirmed by VAD -> first audio byte leaves the server
        "ttfab_after_endpoint_ms": _diff(r, "t_audio_sent", "t_stop"),
        # user stopped speaking -> first audio of ANY kind (acknowledgment clip or answer)
        "first_sound_server_ms": _first_sound(r),
        "vad_pause_ms": _diff(r, "t_pause", "t_last_voiced"),
        "vad_endpoint_ms": _diff(r, "t_stop", "t_last_voiced"),
        "asr_finalize_ms": _diff(r, "t_transcript", "t_pause"),
        "llm_ttft_ms": _diff(r, "t_llm_first_token", "t_llm_request"),
        "first_chunk_ms": _diff(r, "t_first_chunk", "t_llm_first_token"),
        "tts_ttfb_ms": _diff(r, "t_tts_first_audio", "t_first_chunk"),
        # how much earlier than end-of-turn the model was called (speculation gain)
        "speculative_head_start_ms": _diff(r, "t_stop", "t_llm_request"),
        "barge_detect_ms": _diff(r, "t_barge_detect", "t_barge_onset"),
        "barge_cancel_ms": _diff(r, "t_cancelled", "t_barge_detect"),
        "barge_client_ack_ms": _diff(r, "t_client_stop_ack", "t_barge_detect"),
    }
    if r.get("client_e2e_ttfab_ms") is not None:
        d["client_e2e_ttfab_ms"] = r["client_e2e_ttfab_ms"]
    if r.get("client_e2e_first_sound_ms") is not None:
        d["client_e2e_first_sound_ms"] = r["client_e2e_first_sound_ms"]
    if r.get("client_stop_ms") is not None:
        d["client_stop_ms"] = r["client_stop_ms"]
    return d


def timeline(r: dict) -> dict[str, Any]:
    """Segments relative to the moment the user stopped speaking (for the UI waterfall)."""
    base = r.get("t_last_voiced")
    if base is None:
        return {"segments": [], "markers": []}

    def rel(k: str) -> float | None:
        return None if r.get(k) is None else round(r[k] - base, 1)

    segs = []
    for label, a, b in [
        ("VAD: pause detected", "t_last_voiced", "t_pause"),
        ("ASR: finalize transcript", "t_pause", "t_transcript"),
        ("VLM: time to first token", "t_llm_request", "t_llm_first_token"),
        ("First speakable chunk", "t_llm_first_token", "t_first_chunk"),
        ("TTS: time to first audio", "t_first_chunk", "t_tts_first_audio"),
        ("VAD: end of turn confirmed", "t_last_voiced", "t_stop"),
    ]:
        s, e = rel(a), rel(b)
        if s is not None and e is not None:
            segs.append({"label": label, "start": s, "end": e})
    markers = []
    if rel("t_audio_sent") is not None:
        markers.append({"label": "first audio sent (server)", "at": rel("t_audio_sent")})
    if rel("t_ack_sent") is not None:
        markers.append({"label": "acknowledgment sent (server)", "at": rel("t_ack_sent"), "kind": "ack"})
    return {"segments": segs, "markers": markers}


class MetricsRegistry:
    """Process-wide aggregation across sessions (served at /api/metrics)."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, rec: dict) -> None:
        self.records.append(rec)

    def reset(self) -> None:
        self.records.clear()

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"turns": len([r for r in self.records if not r.get("discarded")])}
        for k in SUMMARY_KEYS:
            vals = [r[k] for r in self.records if isinstance(r.get(k), (int, float))]
            if vals:
                a = np.asarray(vals, dtype=float)
                out[k] = {
                    "n": len(vals),
                    "mean": round(float(a.mean()), 1),
                    "p50": round(float(np.percentile(a, 50)), 1),
                    "p90": round(float(np.percentile(a, 90)), 1),
                    "p95": round(float(np.percentile(a, 95)), 1),
                    "min": round(float(a.min()), 1),
                    "max": round(float(a.max()), 1),
                }
        out["speculative_discarded"] = len([r for r in self.records if r.get("discarded")])
        return out


REGISTRY = MetricsRegistry()


class MetricsRecorder:
    FINALIZE_DELAY_S = 2.5  # wait for the browser's own measurements before writing the record

    def __init__(self, bus: EventBus, s: Settings, session_id: str, registry: MetricsRegistry = REGISTRY):
        self.bus = bus
        self.registry = registry
        self.session_id = session_id
        Path(s.metrics_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(s.metrics_dir) / f"session-{session_id}.jsonl"
        self.records: dict[int, dict] = {}
        self._written: set[int] = set()

    async def run(self) -> None:
        sub = self.bus.subscribe(TurnTraceUpdate, AudioSent, ClientMessage, TurnEnded)
        async for ev in sub:
            if isinstance(ev, TurnTraceUpdate):
                rec = self._rec(ev.turn_id)
                rec.update(ev.data)
                if ev.data.get("discarded"):
                    self._schedule_write(ev.turn_id, 0.5)
            elif isinstance(ev, AudioSent):
                self._rec(ev.turn_id)["t_ack_sent" if ev.kind == "ack" else "t_audio_sent"] = ev.t
            elif isinstance(ev, TurnEnded):
                rec = self._rec(ev.turn_id)
                rec["ended"] = True
                self._schedule_write(ev.turn_id, self.FINALIZE_DELAY_S)
            elif isinstance(ev, ClientMessage):
                d = ev.data
                tid = d.get("turn_id")
                if not isinstance(tid, int):
                    continue
                rec = self._rec(tid)
                if d.get("type") == "client_metrics":
                    for k in ("e2e_ttfab_ms", "e2e_first_sound_ms", "output_latency_ms", "first_audio_network_ms", "e2e_ttfab_incl_output_ms"):
                        if d.get(k) is not None:
                            rec["client_" + k] = d[k]
                elif d.get("type") == "playback_stopped":
                    rec["t_client_stop_ack"] = ev.t
                    rec["client_stop_ms"] = d.get("client_stop_ms")
                    rec["client_played_ms"] = d.get("played_ms")
                else:
                    continue
            else:
                continue
            tid = getattr(ev, "turn_id", None) or (ev.data.get("turn_id") if isinstance(ev, ClientMessage) else None)
            if isinstance(tid, int):
                self._publish(tid)

    def _rec(self, turn_id: int) -> dict:
        return self.records.setdefault(turn_id, {"turn_id": turn_id, "session": self.session_id})

    def _publish(self, turn_id: int) -> None:
        r = self.records[turn_id]
        if r.get("discarded"):
            return
        self.bus.publish(
            MetricsUpdate(
                data={
                    "type": "metrics",
                    "turn_id": turn_id,
                    "user_text": r.get("user_text"),
                    "speculative_start": r.get("speculative_start"),
                    "interrupted": r.get("interrupted", False),
                    "frames_sent": r.get("frames_sent"),
                    "frames_in_window": r.get("frames_in_window"),
                    "vision_path": r.get("vision_path"),
                    "llm_retries": r.get("llm_retries", 0),
                    "answer_fallback": bool(r.get("answer_fallback")),
                    "restarted_for_new_view": bool(r.get("restarted_for_new_view")),
                    "escalated": bool(r.get("escalated")),
                    **derive(r),
                    **timeline(r),
                }
            )
        )

    def _schedule_write(self, turn_id: int, delay: float) -> None:
        asyncio.get_running_loop().call_later(delay, self._write, turn_id)

    def _write(self, turn_id: int) -> None:
        if turn_id in self._written:
            return
        self._written.add(turn_id)
        r = self.records.get(turn_id)
        if r is None:
            return
        rec = {**r, **derive(r)}
        self.registry.add(rec)
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError as e:
            log.warning("could not write metrics: %s", e)

    def flush(self) -> None:
        for tid in list(self.records):
            self._write(tid)
