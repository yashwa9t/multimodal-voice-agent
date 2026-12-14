"""Vision-language model clients (streaming)."""
from __future__ import annotations

from ..config import Settings
from .base import LLMClient


def groq_settings(s: Settings) -> Settings:
    """Groq is an OpenAI-compatible API: same client, its own URL/key, reasoning off.
    VLM_MODEL is used if it names a non-Gemini model, otherwise GROQ_MODEL."""
    model = s.vlm_model if s.vlm_model and not s.vlm_model.startswith("gemini") else s.groq_model
    return s.model_copy(update={
        "vlm_provider": "openai", "vlm_base_url": s.groq_base_url, "vlm_api_key": s.groq_api_key or s.vlm_api_key,
        # reasoning_effort only exists for Groq's reasoning models (Qwen); others reject the field
        "vlm_auth_header": "bearer", "vlm_reasoning_effort": "none" if "qwen" in model else "", "vlm_model": model,
        "vlm_image_detail": "",
    })


def make_llm(s: Settings) -> LLMClient:
    if s.vlm_provider == "groq":
        from .openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(groq_settings(s))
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


def make_answer_llm(s: Settings) -> LLMClient | None:
    """Describe mode can answer with a separate, faster *text* model (ANSWER_PROVIDER/ANSWER_MODEL)."""
    if s.vision_mode != "describe" or not s.answer_provider:
        return None
    model = s.answer_model or ("llama-3.1-8b-instant" if s.answer_provider == "groq" else s.vlm_model)
    return make_llm(s.model_copy(update={"vlm_provider": s.answer_provider, "vlm_model": model}))
