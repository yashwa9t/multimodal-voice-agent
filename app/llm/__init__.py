"""Vision-language model clients (streaming)."""
from __future__ import annotations

from ..config import Settings
from .base import LLMClient


def make_llm(s: Settings) -> LLMClient:
    if s.vlm_provider == "openai":
        from .openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(s)
    if s.vlm_provider == "gemini":
        from .gemini_native import GeminiNativeLLM

        return GeminiNativeLLM(s)
    if s.vlm_provider == "mock":
        from .mock import MockLLM

        return MockLLM(s)
    raise ValueError(f"unknown VLM_PROVIDER {s.vlm_provider!r}")
