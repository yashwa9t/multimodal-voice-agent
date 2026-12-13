"""Offline stand-in for the vision-language model.

It really looks at the newest attached frame: it reports the dominant colour,
so tests can check that the right (latest) image reached the model. Latency is
simulated with a configurable time-to-first-token and token rate.
"""
from __future__ import annotations

import asyncio
import base64
import colorsys
import io
from typing import AsyncIterator

import numpy as np
from PIL import Image

from ..config import Settings
from .base import LLMClient

_HUES = [(0, "red"), (30, "orange"), (55, "yellow"), (120, "green"), (180, "cyan"), (230, "blue"), (280, "purple"), (320, "pink"), (360, "red")]


def colour_name(rgb: np.ndarray) -> str:
    r, g, b = (float(v) / 255.0 for v in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.8 else "gray"
    hue = h * 360
    return min(_HUES, key=lambda hv: abs(hv[0] - hue))[1]


def dominant_colour(b64: str) -> str:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((32, 32))
    px = np.asarray(img, dtype=np.float32).reshape(-1, 3)
    sat = px.max(axis=1) - px.min(axis=1)
    # Prefer saturated pixels (the "object"), fall back to the mean colour.
    chosen = px[sat > 60] if (sat > 60).sum() > 20 else px
    return colour_name(chosen.mean(axis=0))


class MockLLM(LLMClient):
    name = "mock"

    def __init__(self, s: Settings):
        self.s = s

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        last = messages[-1]["content"]
        images = []
        user_text = ""
        if isinstance(last, list):
            for part in last:
                if part.get("type") == "image_url":
                    images.append(part["image_url"]["url"].split(",", 1)[1])
                elif part.get("type") == "text":
                    user_text = part["text"]
        else:
            user_text = str(last)
        if images:
            reply = (
                f"I can see something mostly {dominant_colour(images[-1])} in the latest frame. "
                f"I looked at {len(images)} frame{'s' if len(images) > 1 else ''} for your question. "
                "This is the offline mock model, so add real API keys for real answers."
            )
        else:
            reply = "I can't see any camera frames yet. This is the offline mock model."
        await asyncio.sleep(self.s.mock_llm_ttft_ms / 1000.0)
        delay = 1.0 / max(self.s.mock_llm_tokens_per_s, 1.0)
        words = reply.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(delay)
