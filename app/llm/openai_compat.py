"""Streaming chat completions against any OpenAI-compatible endpoint.

Works with Gemini (generativelanguage.googleapis.com/v1beta/openai/), OpenAI,
Groq, OpenRouter, Together, a local vLLM or Ollama server... Images go in as
base64 data URLs inside `image_url` content parts.

Latency details that matter:
  * one shared httpx client -> the TCP+TLS connection is reused across turns;
  * `keepalive_expiry` is long and `warmup()` is called periodically, so the
    connection is warm when the user speaks (a cold TLS handshake to a far-away
    region can cost several hundred ms);
  * HTTP/2 when available, so cancelling a request (barge-in) resets one stream
    instead of tearing down the connection.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

from ..config import Settings
from .base import LLMClient

log = logging.getLogger("llm")

try:  # HTTP/2 needs the optional `h2` package (installed via httpx[http2])
    import h2  # noqa: F401

    HTTP2 = True
except ImportError:  # pragma: no cover
    HTTP2 = False


class LLMError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(msg)
        self.status = status  # HTTP status (429 = rate limited)
        self.retry_after = retry_after  # seconds, from the Retry-After header


def _retry_after(r) -> float | None:
    try:
        return float(r.headers.get("retry-after", ""))
    except ValueError:
        return None


async def strip_think(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Drop <think>...</think> reasoning that some models put in the answer text, so it is never
    spoken. Works when a tag is split across streamed chunks."""
    buf, inside = "", False
    async for c in chunks:
        buf += c
        out = ""
        while buf:
            tag = "</think>" if inside else "<think>"
            i = buf.find(tag)
            if i >= 0:
                if not inside:
                    out += buf[:i]
                buf, inside = buf[i + len(tag):], not inside
                continue
            keep = next((k for k in range(min(len(tag) - 1, len(buf)), 0, -1) if tag.startswith(buf[-k:])), 0)
            if not inside:
                out += buf[: len(buf) - keep]
            buf = buf[len(buf) - keep:]
            break
        if out:
            yield out
    if buf and not inside:
        yield buf


RETRY_STATUS = {429, 503}  # rate limit (free tiers!) / overloaded
RETRIES = 2
RETRY_BACKOFF_S = 0.4
# Optional fields some models refuse (e.g. Claude: "`temperature` is deprecated for this model").
# If a 400 error names one of them, it is dropped and the request is sent again; the refusal is
# remembered per (service, model), so only the very first request pays for it.
OPTIONAL_FIELDS = ("temperature", "reasoning_effort")
_REFUSED: dict[tuple[str, str], set[str]] = {}


class OpenAICompatLLM(LLMClient):
    name = "openai-compatible"

    def __init__(self, s: Settings):
        if not s.vlm_api_key:
            raise ValueError("VLM_PROVIDER=openai needs VLM_API_KEY")
        self.s = s
        self.base = s.vlm_base_url.rstrip("/")
        self.retries = 0  # requests retried after 429/503 (rate limit / overloaded); recorded per turn
        self.max_retries = RETRIES  # the fast answer model uses 0: failing fast lets the vision model answer
        # Most providers want "Authorization: Bearer <key>"; Google's newer "AQ." keys may
        # need "x-goog-api-key" instead (VLM_AUTH_HEADER=x-goog-api-key).
        if s.vlm_auth_header.lower() == "x-goog-api-key":
            auth = {"x-goog-api-key": s.vlm_api_key}
        else:
            auth = {"Authorization": f"Bearer {s.vlm_api_key}"}
        self.client = httpx.AsyncClient(
            http2=HTTP2,
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            headers=auth,
        )

    async def warmup(self) -> None:
        try:
            await self.client.get(f"{self.base}/models", timeout=5.0)
        except Exception as e:
            log.debug("warmup failed: %s", e)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body: dict = {
            "model": self.s.vlm_model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.s.vlm_max_tokens,
            "temperature": self.s.vlm_temperature,
        }
        if self.s.vlm_reasoning_effort:
            body["reasoning_effort"] = self.s.vlm_reasoning_effort
        refused = _REFUSED.setdefault((self.base, self.s.vlm_model), set())
        for f in refused:
            body.pop(f, None)
        rate_tries = 0
        while True:  # ends: every 400-retry removes a field; rate-limit retries are capped by max_retries
            async with self.client.stream("POST", f"{self.base}/chat/completions", json=body) as r:
                if r.status_code == 400:
                    detail = (await r.aread()).decode("utf-8", "replace")
                    bad = [f for f in OPTIONAL_FIELDS if f in body and f in detail]
                    if not bad:
                        raise LLMError(f"VLM request failed (400): {detail[:600]}", 400)
                    log.warning("model %s refuses %s: sending again without it", self.s.vlm_model, ", ".join(bad))
                    for f in bad:
                        body.pop(f)
                        refused.add(f)
                    continue
                if r.status_code in RETRY_STATUS and rate_tries < self.max_retries:
                    await r.aread()  # rate-limited / overloaded: short back-off, then one more try
                    rate_tries += 1
                    self.retries += 1
                    log.warning("VLM returned %s, retrying", r.status_code)
                    await asyncio.sleep(RETRY_BACKOFF_S * rate_tries)
                    continue
                if r.status_code >= 400:
                    detail = (await r.aread()).decode("utf-8", "replace")[:600]
                    raise LLMError(f"VLM request failed ({r.status_code}): {detail}", r.status_code, _retry_after(r))
                async for delta in strip_think(self._deltas(r)):
                    yield delta
                return

    @staticmethod
    async def _deltas(r) -> AsyncIterator[str]:
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("error"):
                raise LLMError(str(obj["error"])[:600])
            for choice in obj.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if content:
                    yield content

    async def close(self) -> None:
        await self.client.aclose()
