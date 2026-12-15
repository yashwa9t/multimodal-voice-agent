"""All tunables live here. Every field can be overridden with an environment
variable of the same name in UPPER_CASE (or a line in `.env`)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SYSTEM_PROMPT = (
    "You are a real-time voice assistant that sees the user's surroundings through their webcam. "
    "Everything you write is spoken aloud, so put the direct answer in the first few words, use one "
    "or two short sentences (under 35 words), and never use markdown, lists, emojis or symbols. "
    "You receive the view either as camera frames (oldest to newest; the last frame is the current "
    "view) or as a written description of the current view. Base every visual answer only on what is "
    "visible now: read text, numbers and signs exactly as written; count carefully, one by one; say "
    "left and right as they appear in the image; name colours plainly. If something is too small, "
    "blurry, dark, partly hidden or out of view, say so in a few words instead of guessing. In "
    "follow-up questions, words like it, that or the one refer to what was just discussed, and you may "
    "use the earlier conversation to answer questions about what was shown before. The question comes "
    "from speech recognition and may contain a misheard word: if a word makes no sense for the scene, "
    "answer for the closest-sounding word that does (for example, read may mean red). Don't describe the scene "
    "unless asked."
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ------------------------------------------------------------------ server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # --------------------------------------------------------------- providers
    asr_provider: str = "deepgram"  # deepgram | openai | mock
    vlm_provider: str = "openai"  # openai (any OpenAI-compatible API) | gemini (Google native) | groq | mock
    tts_provider: str = "deepgram"  # deepgram | openai | mock
    vad_provider: str = "silero"  # silero | energy

    # Deepgram (speech-to-text + text-to-speech)
    deepgram_api_key: str = ""
    deepgram_host: str = "api.deepgram.com"
    deepgram_asr_model: str = "nova-3"
    deepgram_asr_language: str = "en"
    deepgram_tts_model: str = "aura-2-thalia-en"
    deepgram_tts_container: str = "none"  # 'none' = raw PCM; 'wav' also works (header is stripped)

    # Vision-language model, OpenAI-compatible chat completions (Gemini, OpenAI, Groq, OpenRouter, Ollama...)
    vlm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    vlm_api_key: str = ""
    vlm_model: str = "gemini-3.5-flash-lite"
    vlm_max_tokens: int = 300
    vlm_temperature: float = 0.4
    vlm_reasoning_effort: str = "minimal"  # sent as `reasoning_effort`; set empty to omit
    vlm_image_detail: str = ""  # OpenAI-style hint ('low' saves tokens on OpenAI); empty = omit
    vlm_auth_header: str = "bearer"  # bearer | x-goog-api-key (some Google "AQ." keys need the latter)
    # VLM_PROVIDER=groq: Groq's OpenAI-compatible API (very low time-to-first-token). Key from
    # console.groq.com (starts with gsk_); reasoning is switched off for speed.
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_base_url: str = "https://api.groq.com/openai/v1/"
    # Image detail for Gemini (VLM_PROVIDER=gemini): low = 280 tokens/image on Gemini 3 instead of
    # 1,120 by default. Fewer image tokens = less prefill = faster first token. low|medium|high|'' (default)
    vlm_media_resolution: str = "low"
    # Native Gemini API (VLM_PROVIDER=gemini). Vertex AI express mode:
    # https://aiplatform.googleapis.com/v1/publishers/google
    gemini_native_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # Alternative ASR: OpenAI-compatible Whisper endpoint (batch, e.g. Groq or OpenAI)
    openai_asr_base_url: str = "https://api.groq.com/openai/v1/"
    openai_asr_api_key: str = ""
    openai_asr_model: str = "whisper-large-v3-turbo"

    # Alternative TTS: OpenAI-compatible /audio/speech returning raw 24 kHz PCM
    openai_tts_base_url: str = "https://api.openai.com/v1/"
    openai_tts_api_key: str = ""
    openai_tts_model: str = "gpt-4o-mini-tts"
    openai_tts_voice: str = "alloy"

    # ------------------------------------------------------------------- audio
    input_sample_rate: int = 16000  # mic audio from the browser (Silero + ASR expect 16 kHz)
    output_sample_rate: int = 24000  # synthesized speech sent to the browser

    # ------------------------------------------------- VAD / turn-taking (Phase 1, 4)
    silero_model_path: str = "models/silero_vad.onnx"
    vad_threshold: float = 0.5  # speech probability needed to *start* speech
    vad_neg_threshold: float = 0.35  # below this a frame counts as silence (hysteresis)
    vad_min_speech_ms: int = 96  # speech must last this long before we call it speech
    vad_eager_pause_ms: int = 160  # silence after which we start a *speculative* reply
    vad_end_silence_ms: int = 320  # silence after which the user's turn is over
    barge_in_threshold: float = 0.6  # stricter thresholds while the bot is talking,
    barge_in_min_speech_ms: int = 128  # so echo / coughs don't interrupt it
    energy_vad_threshold_db: float = -38.0  # only used by the 'energy' fallback VAD
    asr_finalize_timeout_ms: int = 450

    # ------------------------------------------- smart turn detection (Deepgram Flux)
    turn_detector: str = "vad"  # vad = Silero + silence timers | flux = Deepgram Flux decides turn ends
    flux_model: str = "flux-general-en"
    flux_eot_threshold: float = 0.7  # confidence for EndOfTurn (0.5-0.9); lower = faster, more cut-offs
    flux_eager_eot_threshold: float = 0.4  # confidence for EagerEndOfTurn (0.3-0.9); 0 disables eager mode
    flux_eot_timeout_ms: int = 3000  # silence after which the turn ends regardless
    flux_url: str = ""  # override the WebSocket URL (tests / regional endpoints)
    flux_commit_on_eager: bool = False  # speak at Flux's EagerEndOfTurn instead of waiting for EndOfTurn
    # "Think while listening": start the reply from the live transcript as soon as it reads like a
    # finished sentence (ends with ? . !), before any pause is detected. It is only spoken if the
    # final transcript says the same thing; otherwise it is thrown away and the normal path runs.
    speculate_on_interim: bool = False

    # ------------------------------------------------------ vision (Phase 2)
    vision_buffer_size: int = 8  # keyframes kept in memory
    vision_max_frames_per_turn: int = 2  # keyframes attached to one model request (fewer = faster prefill)
    vision_change_threshold: float = 0.12  # change score vs last keyframe that counts as "new" (see bench/eval_frame_filter.py)
    vision_stable_threshold: float = 0.06  # frame-to-frame change below this = scene has settled
    vision_min_interval_ms: int = 250  # never keep keyframes faster than this
    vision_max_motion_interval_ms: int = 1000  # during continuous motion keep one at least this often
    vision_lookback_ms: int = 4000  # keyframes older than (utterance start - this) are not sent
    vision_send_max_side: int = 512  # longest side of images sent to the model
    vision_jpeg_quality: int = 75
    vision_tokens_per_image: int = 280  # token accounting: Gemini 3 = 280 at low media resolution, 1,120 default
    # Auto-exposure: a keyframe whose average brightness is below vision_dim_luma (0-255) is brightened
    # with one gain for all colour channels (keeps the hue) before any model sees it. In a dark room the
    # camera makes an orange object look brown; the gain gives the model back its real colour.
    vision_auto_exposure: bool = True
    vision_dim_luma: float = 60.0
    vision_target_luma: float = 110.0
    vision_max_gain: float = 4.0
    # images:   attach the keyframes to every question (default)
    # describe: describe each keyframe in the background as soon as it is captured (app/describer.py);
    #           questions then carry ~60 words of text instead of pictures, and can go to a fast text model
    vision_mode: str = "images"
    answer_provider: str = ""  # describe mode: "" = the VLM itself, or groq / gemini / openai for a faster text model
    answer_model: str = ""  # default on Groq: qwen/qwen3.8-27b (thinking off); openai/gpt-oss-20b also works
    # ANSWER_PROVIDER=openai: any OpenAI-compatible service (Claude, Together, a local server...)
    answer_base_url: str = ""  # e.g. https://api.anthropic.com/v1/
    answer_api_key: str = ""
    answer_reasoning_effort: str = ""  # "" = don't send the field
    answer_max_tokens: int = 120  # spoken answers are under ~35 words
    # describe mode: when the scene changed right before the question, start the picture request and
    # let the description answer instead if it is ready first (app/orchestrator.py _answer_deltas)
    describe_race: bool = True
    # describe mode with a fast answer model: it replies LOOK when the description lacks what the question
    # needs, and the vision model then answers from the picture ("look again")
    describe_escalate: bool = True

    # ------------------------------------------- instant acknowledgment (perceived latency)
    ack_enabled: bool = False  # play a short "Hmm." if the answer isn't ready right after your turn ends
    ack_after_ms: int = 0  # wait this long after end-of-turn before deciding to play it
    ack_phrases: str = "Hmm.|Okay.|Let me see."

    # ---------------------------------------------------------- conversation
    history_turns: int = 6
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # ------------------------------------------------------------------ mocks
    mock_llm_ttft_ms: int = 180
    mock_llm_tokens_per_s: float = 60.0
    mock_tts_ttfb_ms: int = 90
    mock_asr_latency_ms: int = 60

    # ---------------------------------------------------------------- metrics
    metrics_dir: str = "metrics"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def config_warnings(s: Settings) -> list[str]:
    """Plain-language warnings about settings that won't do what you probably expect."""
    w = []
    if s.vlm_provider == "groq" and not (s.groq_api_key or s.vlm_api_key.startswith("gsk_")):
        w.append("VLM_PROVIDER=groq needs GROQ_API_KEY (from console.groq.com, starts with gsk_).")
    if s.vision_mode not in ("images", "describe"):
        w.append(f"VISION_MODE={s.vision_mode!r} is not 'images' or 'describe'; using images.")
    if s.answer_provider and s.vision_mode != "describe":
        w.append("ANSWER_PROVIDER only applies with VISION_MODE=describe.")
    if s.answer_provider and s.vision_mode == "describe":
        from .llm import answer_key_problem

        if problem := answer_key_problem(s):
            w.append(f"{problem}; the vision model answers instead.")
    if s.flux_commit_on_eager and s.turn_detector != "flux":
        w.append("FLUX_COMMIT_ON_EAGER only applies with TURN_DETECTOR=flux.")
    if s.turn_detector == "flux" and not s.deepgram_api_key:
        w.append("TURN_DETECTOR=flux needs DEEPGRAM_API_KEY: no turns will be detected.")
    if s.vlm_provider == "openai" and s.vlm_media_resolution and "googleapis" in s.vlm_base_url:
        w.append(
            "VLM_MEDIA_RESOLUTION only works with VLM_PROVIDER=gemini (native API); with the OpenAI-compatible "
            "endpoint Gemini 3 bills ~1,120 tokens per image. Run `python -m scripts.check_providers`."
        )
    if s.vlm_reasoning_effort not in ("", "minimal", "none", "low"):
        w.append(f"VLM_REASONING_EFFORT={s.vlm_reasoning_effort}: thinking before answering can add seconds of latency.")
    if s.vad_eager_pause_ms <= 0 or s.vad_eager_pause_ms >= s.vad_end_silence_ms:
        w.append("Speculative start is off (VAD_EAGER_PAUSE_MS must be > 0 and < VAD_END_SILENCE_MS).")
    if s.vad_end_silence_ms < 200:
        w.append("VAD_END_SILENCE_MS < 200 will often cut people off mid-sentence.")
    if s.ack_enabled and s.tts_provider == "mock":
        w.append("ACK_ENABLED with the mock TTS plays tones, not words.")
    return w
