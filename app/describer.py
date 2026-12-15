"""Describe-ahead: turn each new keyframe into a short text description in the background.

Why: the vision model's slowest part is looking at pictures. Without this, every question
pays for it *after* the user stops talking. With VISION_MODE=describe, each keyframe is
described as soon as the scene changes (while the user is still looking/talking), so at
question time the model only reads ~60 words of text, and any fast *text* model can answer.

It is also exactly what Phase 2 asks for: "extract critical semantic visual information"
from the stream instead of pushing raw frames into the context window.

Safety rule: a description is used only if it describes the *current* view (the newest
keyframe). If the scene changed and its description isn't ready yet, the turn sends the
image itself, so a stale description can never answer a question. While that image request
runs, the turn also waits for the description that is being written (`wait_for`): whichever
is ready first answers (see Orchestrator._answer_deltas).
"""
from __future__ import annotations

import asyncio
import collections
import logging
from dataclasses import dataclass

from .config import Settings
from .events import now_ms
from .llm.base import LLMClient
from .vision import Keyframe

log = logging.getLogger("describer")

DESCRIBE_PROMPT = (
    "You are the eyes of a voice assistant. Describe the camera image as plain facts in at most "
    "70 words. Start with the main subject (the largest or most central thing), then every other "
    "object or person: their colours, shapes and positions (left, right, top, "
    "bottom, centre; left and right as seen in the image), how many of each, and any text, "
    "letters, numbers or digits exactly as written. No opinions, no guesses, no preamble."
)


@dataclass(slots=True)
class Caption:
    kf_seq: int
    kf_t: float  # when the keyframe was captured (ms, perf clock)
    text: str
    t_ready: float  # when the description finished
    describe_ms: float  # how long the model took (off the critical path)


class SceneDescriber:
    def __init__(self, s: Settings, llm: LLMClient):
        self.s = s
        self.llm = llm
        self.captions: collections.OrderedDict[int, Caption] = collections.OrderedDict()
        self._task: asyncio.Task | None = None
        self._task_seq: int | None = None  # keyframe being described right now
        self._waiters: dict[int, list[asyncio.Future]] = {}
        self.described = 0
        self.superseded = 0

    # Called by VisualBuffer for every keyframe it keeps.
    def on_keyframe(self, kf: Keyframe) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()  # a newer view makes the running description pointless
            self.superseded += 1
        self._task_seq = kf.seq
        self._task = asyncio.get_event_loop().create_task(self._describe(kf), name=f"describe-{kf.seq}")

    def describing(self, seq: int) -> bool:
        """Is the description of keyframe `seq` being written right now?"""
        return self._task is not None and not self._task.done() and self._task_seq == seq

    async def wait_for(self, seq: int, timeout_s: float) -> Caption | None:
        """The description of keyframe `seq`, waiting up to `timeout_s` if it is being written.
        None if it isn't being written, fails, is superseded by a newer view, or takes too long."""
        if seq in self.captions:
            return self.captions[seq]
        if not self.describing(seq):
            return None
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiters.setdefault(seq, []).append(fut)
        try:
            return await asyncio.wait_for(fut, timeout_s)
        except asyncio.TimeoutError:
            return None
        finally:
            waiting = self._waiters.get(seq)
            if waiting and fut in waiting:
                waiting.remove(fut)

    def _resolve(self, seq: int, caption: Caption | None) -> None:
        for fut in self._waiters.pop(seq, []):
            if not fut.done():
                fut.set_result(caption)

    async def _describe(self, kf: Keyframe) -> None:
        t0 = now_ms()
        messages = [
            {"role": "system", "content": DESCRIBE_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{kf.b64}"}},
                {"type": "text", "text": "Describe this camera frame."},
            ]},
        ]
        try:
            parts = []
            async for delta in self.llm.stream(messages):
                parts.append(delta)
            text = " ".join("".join(parts).split())
        except asyncio.CancelledError:
            self._resolve(kf.seq, None)
            raise
        except Exception as e:
            log.warning("could not describe keyframe %s: %s", kf.seq, e)
            self._resolve(kf.seq, None)
            return
        if not text:
            self._resolve(kf.seq, None)
            return
        caption = Caption(kf.seq, kf.t, text, now_ms(), now_ms() - t0)
        self.captions[kf.seq] = caption
        while len(self.captions) > 4:
            self.captions.popitem(last=False)
        self.described += 1
        self._resolve(kf.seq, caption)
        log.debug("keyframe %s described in %.0f ms: %s", kf.seq, now_ms() - t0, text)

    def captions_for(self, frames: list[Keyframe]) -> list[Caption] | None:
        """Descriptions for these keyframes, or None if the newest one isn't described yet."""
        if not frames or frames[-1].seq not in self.captions:
            return None
        return [self.captions[f.seq] for f in frames if f.seq in self.captions]

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        for seq in list(self._waiters):
            self._resolve(seq, None)
