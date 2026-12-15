"""Vision-language model clients (streaming)."""
from __future__ import annotations

from ..config import Settings
from .base import LLMClient


def groq_settings(s: Settings) -> Settings:
    """Groq is an OpenAI-compatible API: same client, its own URL/key, reasoning off.
    VLM_MODEL is used if it names a non-Gemini model, otherwise GROQ_MODEL."""
    model = s.vlm_model if s.vlm_model and not s.vlm_model.startswith("gemini") else s.groq_model
    # only a Groq key (gsk_...) may be sent to Groq: never fall back to another service's key
    key = s.groq_api_key or (s.vlm_api_key if s.vlm_api_key.startswith("gsk_") else "")
    return s.model_copy(update={
        "vlm_provider": "openai", "vlm_base_url": s.groq_base_url, "vlm_api_key": key,
        "vlm_auth_header": "bearer", "vlm_reasoning_effort": groq_reasoning_effort(model), "vlm_model": model,
        "vlm_image_detail": "",
    })


GROQ_ANSWER_DEFAULT = "qwen/qwen3.8-27b"  # fastest measured on Groq: ~75 ms to the first word (text, thinking off)


def groq_reasoning_effort(model: str) -> str:
    """Thinking before the first word costs latency, so ask for the least the model allows.
    Qwen can switch it off ("none"); GPT-OSS always reasons a little ("low" is its minimum);
    other models reject the field, so it is not sent ("")."""
    if "qwen" in model:
        return "none"
    if "gpt-oss" in model:
        return "low"
    return ""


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


def answer_key_problem(s: Settings) -> str:
    """Why the fast answer model can't be used ("" = it can)."""
    if s.answer_provider == "groq" and not groq_settings(s).vlm_api_key:
        return "ANSWER_PROVIDER=groq needs GROQ_API_KEY (starts with gsk_)"
    if s.answer_provider == "openai" and s.answer_base_url and s.answer_base_url != s.vlm_base_url and not s.answer_api_key:
        return "ANSWER_BASE_URL is another service: it needs its own ANSWER_API_KEY"
    return ""


def make_answer_llm(s: Settings) -> LLMClient | None:
    """Describe mode can answer with a separate, faster *text* model (ANSWER_PROVIDER/ANSWER_MODEL).
    Returns None (the vision model then answers) if the settings are incomplete: a key is never
    sent to a service it doesn't belong to."""
    if s.vision_mode != "describe" or not s.answer_provider:
        return None
    if answer_key_problem(s):
        return None
    model = s.answer_model or (GROQ_ANSWER_DEFAULT if s.answer_provider == "groq" else s.vlm_model)
    # answers are under ~35 words: a small token budget also counts less against free-tier rate limits
    update = {"vlm_provider": s.answer_provider, "vlm_model": model, "vlm_max_tokens": s.answer_max_tokens}
    if s.answer_provider == "openai":  # its own service: URL, key and thinking setting
        update |= {"vlm_base_url": s.answer_base_url or s.vlm_base_url, "vlm_api_key": s.answer_api_key or s.vlm_api_key,
                   "vlm_auth_header": "bearer", "vlm_reasoning_effort": s.answer_reasoning_effort}
    llm = make_llm(s.model_copy(update=update))
    llm.max_retries = 0  # on a rate limit, don't wait and retry: the vision model answers right away
    return llm
