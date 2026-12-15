"""Google's native Gemini REST API (`streamGenerateContent`, server-sent events).

Why this exists next to the OpenAI-compatible client: Google AI Studio now
issues keys that start with "AQ.". Google says they work with the native API
and the `x-goog-api-key` header, while some setups reject them on other routes.
The same request format also works for Vertex AI express mode, so one client
covers both:

  Gemini Developer API : GEMINI_NATIVE_BASE_URL=https://generativelanguage.googleapis.com/v1beta
  Vertex AI express    : GEMINI_NATIVE_BASE_URL=https://aiplatform.googleapis.com/v1/publishers/google

The orchestrator still builds OpenAI-style messages; `to_gemini()` converts them
(system -> systemInstruction, assistant -> "model", data-URL images -> inlineData).
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

from ..config import Settings
from .base import LLMClient
from .openai_compat import HTTP2, RETRIES, RETRY_BACKOFF_S, RETRY_STATUS, LLMError

log = logging.getLogger("llm.gemini")


def to_gemini(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-style chat messages -> (system instruction text, Gemini `contents`)."""
    system: list[str] = []
    contents: list[dict] = []
    for m in messages:
        content = m["content"]
        if m["role"] == "system":
            system.append(content if isinstance(content, str) else " ".join(p.get("text", "") for p in content))
            continue
        parts: list[dict] = []
        if isinstance(content, str):
            parts.append({"text": content})
        else:
            for p in content:
                if p.get("type") == "text":
                    parts.append({"text": p["text"]})
                elif p.get("type") == "image_url":
                    header, data = p["image_url"]["url"].split(",", 1)  # data:image/jpeg;base64,....
                    mime = header[5:].split(";", 1)[0] or "image/jpeg"
                    parts.append({"inlineData": {"mimeType": mime, "data": data}})
        role = "model" if m["role"] == "assistant" else "user"
        if contents and contents[-1]["role"] == role:  # Gemini expects alternating turns
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})
    return "\n".join(system), contents


class GeminiNativeLLM(LLMClient):
    name = "gemini-native"

    def __init__(self, s: Settings):
        if not s.vlm_api_key:
            raise ValueError("VLM_PROVIDER=gemini needs VLM_API_KEY")
        self.s = s
        self.base = s.gemini_native_base_url.rstrip("/")
        self.retries = 0  # requests retried after 429/503; recorded per turn
        self.client = httpx.AsyncClient(
            http2=HTTP2,
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
            headers={"x-goog-api-key": s.vlm_api_key},  # header, not ?key=, so the key never lands in URLs/logs
        )

    def url(self) -> str:
        return f"{self.base}/models/{self.s.vlm_model}:streamGenerateContent?alt=sse"

    async def warmup(self) -> None:
        try:
            await self.client.get(f"{self.base}/models", timeout=5.0)
        except Exception as e:
            log.debug("warmup failed: %s", e)

    def build_body(self, messages: list[dict]) -> dict:
        system, contents = to_gemini(messages)
        gen: dict = {"maxOutputTokens": self.s.vlm_max_tokens, "temperature": self.s.vlm_temperature}
        if self.s.vlm_reasoning_effort:  # e.g. "minimal": keep the model from "thinking" before it answers
            gen["thinkingConfig"] = {"thinkingLevel": self.s.vlm_reasoning_effort}
        if self.s.vlm_media_resolution:  # fewer tokens per image -> faster prefill -> faster first token
            gen["mediaResolution"] = f"MEDIA_RESOLUTION_{self.s.vlm_media_resolution.upper()}"
        body: dict = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body = self.build_body(messages)
        for attempt in range(RETRIES + 1):
            async with self.client.stream("POST", self.url(), json=body) as r:
                if r.status_code in RETRY_STATUS and attempt < RETRIES:
                    await r.aread()  # rate-limited / overloaded: short back-off, then one more try
                    self.retries += 1
                    log.warning("Gemini returned %s, retrying", r.status_code)
                    await asyncio.sleep(RETRY_BACKOFF_S * (attempt + 1))
                    continue
                if r.status_code >= 400:
                    detail = (await r.aread()).decode("utf-8", "replace")[:600]
                    raise LLMError(f"Gemini request failed ({r.status_code}): {detail}")
                async for text in self._texts(r):
                    yield text
                return

    @staticmethod
    async def _texts(r) -> AsyncIterator[str]:
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                obj = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if obj.get("error"):
                raise LLMError(str(obj["error"])[:600])
            for cand in obj.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if part.get("text") and not part.get("thought"):  # skip thought summaries
                        yield part["text"]

    async def close(self) -> None:
        await self.client.aclose()
