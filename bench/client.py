"""A scripted 'browser' for benchmarks and tests.

It speaks the same WebSocket protocol as web/app.js: a simulated microphone
streams 32 ms frames in real time (silence when idle, like a real mic), a
simulated webcam sends JPEG frames, and every server message is time-stamped
on arrival so latencies are measured on the client's clock.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

import numpy as np
from websockets.asyncio.client import connect

FRAME_BYTES = 1024  # 512 samples * 2 bytes


def now_ms() -> float:
    return time.perf_counter() * 1000.0


class BenchClient:
    def __init__(self, url: str = "ws://127.0.0.1:8000/ws", video_fps: float = 4.0):
        self.url = url
        self.video_fps = video_fps
        self.ws = None
        self.events: list[tuple[float, dict]] = []
        self.first_audio: dict[int, float] = {}  # first audio of the *answer*
        self.first_sound: dict[int, float] = {}  # first audio of any kind (incl. acknowledgment clip)
        self.audio_bytes: dict[int, int] = {}
        self.sent_audio: dict[int, float] = {}
        self.audio_seq = 0
        self.video_seq = 0
        self.image: bytes | None = None
        self.out_rate = 24000
        self._mic_buf = bytearray()
        self._cond = asyncio.Condition()
        self._tasks: list[asyncio.Task] = []

    # ------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> "BenchClient":
        self.ws = await connect(self.url, max_size=None, open_timeout=10)
        self._tasks = [
            asyncio.create_task(self._rx()),
            asyncio.create_task(self._mic_loop()),
            asyncio.create_task(self._video_loop()),
        ]
        await self.wait_for(lambda e: e["type"] == "ready", timeout=15)
        return self

    async def __aexit__(self, *exc) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.ws.close()

    # ------------------------------------------------------------- receive
    async def _rx(self) -> None:
        async for m in self.ws:
            t = now_ms()
            if isinstance(m, bytes):
                tid = int.from_bytes(m[4:8], "little")
                self.first_sound.setdefault(tid, t)
                if not (m[1] & 1):  # flag 1 = acknowledgment clip
                    self.first_audio.setdefault(tid, t)
                self.audio_bytes[tid] = self.audio_bytes.get(tid, 0) + len(m) - 8
            else:
                d = json.loads(m)
                if d.get("type") == "ready":
                    self.out_rate = d["output_sample_rate"]
                self.events.append((t, d))
            async with self._cond:
                self._cond.notify_all()

    async def wait_for(self, pred: Callable[[dict], bool], timeout: float, since: int = 0) -> tuple[float, dict] | None:
        """Wait for a server JSON message matching `pred` (searching events[since:])."""
        deadline = time.monotonic() + timeout
        idx = since
        async with self._cond:
            while True:
                while idx < len(self.events):
                    t, e = self.events[idx]
                    idx += 1
                    if pred(e):
                        return t, e
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._cond.wait(), remaining)
                except asyncio.TimeoutError:
                    return None

    async def wait_audio(self, turn_id: int, timeout: float) -> float | None:
        deadline = time.monotonic() + timeout
        async with self._cond:
            while turn_id not in self.first_audio:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._cond.wait(), remaining)
                except asyncio.TimeoutError:
                    return None
        return self.first_audio[turn_id]

    def bot_text(self, turn_id: int) -> str:
        return "".join(e["text"] for _, e in self.events if e.get("type") == "bot_text" and e.get("turn_id") == turn_id)

    def audio_ms(self, turn_id: int) -> float:
        return self.audio_bytes.get(turn_id, 0) / 2 / self.out_rate * 1000.0

    # --------------------------------------------------------------- send
    async def send_json(self, obj: dict[str, Any]) -> None:
        await self.ws.send(json.dumps(obj))

    def say(self, pcm16: bytes) -> int:
        """Queue speech on the simulated mic. Returns the seq number of its first frame."""
        pad = (-len(pcm16)) % FRAME_BYTES
        first_seq = self.audio_seq + len(self._mic_buf) // FRAME_BYTES
        self._mic_buf += pcm16 + bytes(pad)
        return first_seq

    def mic_idle(self) -> bool:
        return len(self._mic_buf) == 0

    async def _mic_loop(self) -> None:
        next_t = time.perf_counter()
        silence = bytes(FRAME_BYTES)
        while True:
            if len(self._mic_buf) >= FRAME_BYTES:
                frame = bytes(self._mic_buf[:FRAME_BYTES])
                del self._mic_buf[:FRAME_BYTES]
            else:
                frame = silence
            seq = self.audio_seq
            self.audio_seq += 1
            await self.ws.send(bytes([1]) + seq.to_bytes(4, "little") + frame)
            self.sent_audio[seq] = now_ms()
            next_t += 0.032
            await asyncio.sleep(max(0.0, next_t - time.perf_counter()))

    async def _video_loop(self) -> None:
        while True:
            if self.image is not None:
                seq = self.video_seq
                self.video_seq += 1
                await self.ws.send(bytes([2]) + seq.to_bytes(4, "little") + self.image)
            await asyncio.sleep(1.0 / self.video_fps)


def first_voiced_frame(pcm16: bytes, threshold_db: float = -40.0) -> int:
    """Index of the first 32 ms frame whose loudness exceeds threshold (speech onset)."""
    x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
    for i in range(0, len(x) // 512):
        f = x[i * 512 : (i + 1) * 512]
        if 20 * np.log10(np.sqrt(np.mean(f**2)) + 1e-9) > threshold_db:
            return i
    return 0
