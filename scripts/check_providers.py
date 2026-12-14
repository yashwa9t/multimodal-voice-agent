"""Check API keys and measure provider latency from *your* network.

    python -m scripts.check_providers
    python -m scripts.check_providers --models gemini-3.5-flash-lite,gemini-3.1-flash-lite

What it does:
  1. Deepgram: is the key valid? How fast is text-to-speech (time to first byte)?
  2. Vision model key: for Google keys (the newer ones start with "AQ.") it
     tries every way of calling Gemini (OpenAI-compatible endpoint with two
     kinds of auth header, the native Gemini API, Vertex AI express mode) and
     prints the .env lines for the first route that works.
  3. Times the model's time-to-first-token with a real image, for each model
     you list, so you can put the fastest one in VLM_MODEL.

It uses the app's own client classes, so what works here works in the app.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import statistics
import time

import httpx

from app.config import Settings, get_settings
from app.llm import make_llm

GOOGLE_OPENAI = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Native routes first: they support low media resolution (4x fewer image tokens) and thinking control.
ROUTES = [
    ("Native Gemini API (AI Studio key)", {"vlm_provider": "gemini", "gemini_native_base_url": "https://generativelanguage.googleapis.com/v1beta"}),
    ("Native Vertex AI express mode", {"vlm_provider": "gemini", "gemini_native_base_url": "https://aiplatform.googleapis.com/v1/publishers/google"}),
    ("OpenAI-compatible endpoint + Bearer header", {"vlm_provider": "openai", "vlm_base_url": GOOGLE_OPENAI, "vlm_auth_header": "bearer"}),
    ("OpenAI-compatible endpoint + x-goog-api-key", {"vlm_provider": "openai", "vlm_base_url": GOOGLE_OPENAI, "vlm_auth_header": "x-goog-api-key"}),
]
# Claude API keys start with "sk-ant-"; Anthropic offers an OpenAI-compatible endpoint (fine for testing)
ANTHROPIC_ROUTE = ("Claude API (OpenAI-compatible)", {"vlm_provider": "openai", "vlm_base_url": "https://api.anthropic.com/v1/",
                                                      "vlm_auth_header": "bearer", "vlm_reasoning_effort": "", "vlm_media_resolution": ""})
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"
OPENAI_ROUTE = ("OpenAI", {"vlm_provider": "openai", "vlm_base_url": "https://api.openai.com/v1/", "vlm_auth_header": "bearer", "vlm_reasoning_effort": ""})
# Groq keys start with "gsk_" (free at console.groq.com). Very fast inference; vision via Qwen.
GROQ_ROUTE = ("Groq (OpenAI-compatible)", {"vlm_provider": "openai", "vlm_base_url": "https://api.groq.com/openai/v1/",
                                           "vlm_auth_header": "bearer", "vlm_reasoning_effort": "none", "vlm_media_resolution": ""})
GROQ_DEFAULT_MODEL = "qwen/qwen3.8-27b"
ENV_NAMES = {
    "vlm_provider": "VLM_PROVIDER",
    "vlm_base_url": "VLM_BASE_URL",
    "vlm_auth_header": "VLM_AUTH_HEADER",
    "gemini_native_base_url": "GEMINI_NATIVE_BASE_URL",
    "vlm_reasoning_effort": "VLM_REASONING_EFFORT",
    "vlm_media_resolution": "VLM_MEDIA_RESOLUTION",
}


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def image_messages() -> list[dict]:
    from bench.assets import make_images, to_jpeg

    b64 = base64.b64encode(to_jpeg(make_images()["red_circle.jpg"])).decode()
    return [
        {"role": "system", "content": "Answer in one short sentence."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "What color is the shape?"},
            ],
        },
    ]


def text_messages() -> list[dict]:
    """The same question as image_messages(), but with the picture already put into words
    (what VISION_MODE=describe sends at question time)."""
    return [
        {"role": "system", "content": "Answer in one short sentence."},
        {"role": "user", "content": "[Live camera, described 1.2s ago (current view): a large red circle in the centre "
                                    "of a brown background; a dark gray rectangle at the top left; a light gray rectangle "
                                    "at the bottom right.]\nWhat color is the shape?"},
    ]


async def try_llm(s: Settings, messages: list[dict], llm=None) -> tuple[bool, float | None, str]:
    """One streamed request through the app's own client. Returns (ok, ttft_ms, answer or error).
    Pass `llm` to reuse a warm connection (as the server does); otherwise a fresh client is made."""
    own = llm is None
    llm = llm or make_llm(s)
    t0 = time.perf_counter()
    first, text = None, ""
    try:
        async for delta in llm.stream(messages):
            if first is None:
                first = ms(t0)
            text += delta
        if first is None:
            return False, None, "the model returned no text (it may have spent its whole token budget thinking)"
        return True, first, text.strip()
    except Exception as e:
        return False, None, " ".join(str(e).split())[:160]
    finally:
        if own:
            await llm.close()


# ------------------------------------------------------------------ Deepgram
async def check_deepgram(s: Settings) -> dict:
    out: dict = {}
    if not s.deepgram_api_key:
        print("Deepgram: no DEEPGRAM_API_KEY set (skipping)")
        return out
    async with httpx.AsyncClient(headers={"Authorization": f"Token {s.deepgram_api_key}"}, timeout=15) as c:
        r = await c.get(f"https://{s.deepgram_host}/v1/projects")
        print(f"Deepgram key: {'OK' if r.status_code == 200 else f'FAILED {r.status_code} {r.text[:200]}'}")
        if r.status_code != 200:
            return out
        rtts = []
        for _ in range(3):  # pure network round trip = time to open a TCP connection (no server work)
            t0 = time.perf_counter()
            try:
                _r, w = await asyncio.wait_for(asyncio.open_connection(s.deepgram_host, 443), 5)
                rtts.append(ms(t0))
                w.close()
            except Exception:
                pass
        if rtts:
            out["rtt_ms"] = min(rtts)
            print(f"  network round trip to Deepgram: ~{out['rtt_ms']:.0f} ms (TCP connect)")
        url = f"https://{s.deepgram_host}/v1/speak?model={s.deepgram_tts_model}&encoding=linear16&sample_rate=24000&container={s.deepgram_tts_container}"
        ttfbs = []
        for i in range(4):
            t0 = time.perf_counter()
            async with c.stream("POST", url, json={"text": "Sure, that looks like a red coffee mug."}) as resp:
                if resp.status_code != 200:
                    print("  TTS failed:", resp.status_code, (await resp.aread())[:300])
                    print("  (if it complains about 'container', set DEEPGRAM_TTS_CONTAINER=wav)")
                    return out
                async for _chunk in resp.aiter_bytes():
                    if len(ttfbs) == i:
                        ttfbs.append(ms(t0))
                    # keep reading to the end: an abandoned response closes the connection,
                    # and the next request would then pay for a brand-new connection
        print(f"  TTS time-to-first-byte: first={ttfbs[0]:.0f} ms, warm median={statistics.median(ttfbs[1:]):.0f} ms")
        out["tts_ms"] = statistics.median(ttfbs[1:])
    from websockets.asyncio.client import connect

    t0 = time.perf_counter()
    try:
        async with connect(
            f"wss://{s.deepgram_host}/v1/listen?model={s.deepgram_asr_model}&encoding=linear16&sample_rate=16000",
            additional_headers={"Authorization": f"Token {s.deepgram_api_key}"},
            open_timeout=10,
        ) as ws:
            print(f"  ASR websocket connect: {ms(t0):.0f} ms (one-time, at session start)")
            await ws.send('{"type": "CloseStream"}')
    except Exception as e:
        print("  ASR websocket FAILED:", e)
    t0 = time.perf_counter()
    try:  # Flux (TURN_DETECTOR=flux): speech-to-text with built-in turn detection
        async with connect(
            f"wss://{s.deepgram_host}/v2/listen?model={s.flux_model}&encoding=linear16&sample_rate=16000&eot_threshold={s.flux_eot_threshold}",
            additional_headers={"Authorization": f"Token {s.deepgram_api_key}"},
            open_timeout=10,
        ) as ws:
            print(f"  Flux websocket connect: {ms(t0):.0f} ms -> TURN_DETECTOR=flux is available")
            await ws.send('{"type": "CloseStream"}')
    except Exception as e:
        print("  Flux websocket FAILED (keep TURN_DETECTOR=vad):", e)
    return out


# ---------------------------------------------------------- vision model
async def detect_route(s: Settings) -> Settings | None:
    key = s.vlm_api_key
    if key.startswith("gsk_"):
        routes, kind = [GROQ_ROUTE], "Groq"
        if s.vlm_model.startswith("gemini"):
            s = s.model_copy(update={"vlm_model": GROQ_DEFAULT_MODEL})
    elif key.startswith("sk-ant"):
        routes, kind = [ANTHROPIC_ROUTE], "Anthropic (Claude)"
        if s.vlm_model.startswith("gemini"):
            s = s.model_copy(update={"vlm_model": ANTHROPIC_DEFAULT_MODEL})
    elif key.startswith("sk-"):
        routes, kind = [OPENAI_ROUTE], "OpenAI"
    else:
        routes, kind = ROUTES, ("Google (new 'AQ.' format)" if key.startswith("AQ.") else "Google/other")
    print(f"Vision-model key looks like: {kind}. Trying routes with model {s.vlm_model}:")
    msgs = image_messages()
    working: tuple[str, dict, Settings] | None = None
    for name, update in routes:
        st = s.model_copy(update=update)
        ok, ttft, info = await try_llm(st, msgs)
        if not ok and ("thinking" in info.lower() or "reasoning" in info.lower()) and st.vlm_reasoning_effort:
            update = {**update, "vlm_reasoning_effort": ""}  # model rejects the thinking setting: retry without
            st = s.model_copy(update=update)
            ok, ttft, info = await try_llm(st, msgs)
        if not ok and "resolution" in info.lower() and st.vlm_media_resolution:
            update = {**update, "vlm_media_resolution": ""}  # model rejects media_resolution: retry without
            st = s.model_copy(update=update)
            ok, ttft, info = await try_llm(st, msgs)
        status = f"OK  {ttft:5.0f} ms" if ok else "FAIL      "
        print(f"  {name:46s} {status}  {info}")
        if ok and working is None:
            working = (name, update, st)
    if working is None:
        print(
            "\nNo route worked. Read the errors above:\n"
            "  401/403 -> the key is rejected: create a NEW key in Google AI Studio (ideally in a new project),\n"
            "             and check the Gemini API is enabled for that project;\n"
            "  404     -> the model name doesn't exist on that route: try others with --models;\n"
            "  400     -> a setting isn't accepted: the message says which."
        )
        return None
    name, update, st = working
    print(f"\nWorks via: {name}. Put these lines in your .env:")
    for k, v in update.items():
        print(f"  {ENV_NAMES[k]}={v}")
    print(f"  VLM_MODEL={st.vlm_model}")
    return st


async def list_gemini_models(s: Settings) -> None:
    """Which Gemini models can this key call? (Useful when a model name returns 404.)"""
    async with httpx.AsyncClient(timeout=15, headers={"x-goog-api-key": s.vlm_api_key}) as c:
        r = await c.get(f"{s.gemini_native_base_url}/models", params={"pageSize": 200})
    if r.status_code != 200:
        print("Could not list models:", r.status_code, r.text[:300])
        return
    names = [m["name"].split("/")[-1] for m in r.json().get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    print("Models your key can use for generateContent (fastest are usually 'flash-lite'):")
    for n in sorted(names):
        print("  ", n)


async def time_models(s: Settings, models: list[str], text_only: bool = False) -> dict[str, float]:
    best: dict[str, float] = {}
    msgs = text_messages() if text_only else image_messages()
    print("\n(text-only question: the picture is already described, as in VISION_MODE=describe)" if text_only else "")
    print(f"\n{'model':36s} {'TTFT p50':>9s} {'TTFT min':>9s}  answer")
    for model in models:
        st = s.model_copy(update={"vlm_model": model})
        ttfts, answer, err = [], "", ""
        llm = make_llm(st)  # one client, like the server: later calls reuse the open connection
        for _ in range(5):
            ok, ttft, info = await try_llm(st, msgs, llm)
            if not ok:
                err = info
                break
            ttfts.append(ttft)
            answer = info[:50]
        await llm.close()
        if ttfts:
            warm = ttfts[1:] or ttfts  # the first call includes connection setup
            best[model] = statistics.median(warm)
            print(f"{model:36s} {statistics.median(warm):8.0f}  {min(warm):8.0f}   {answer}")
        else:
            print(f"{model:36s} FAILED: {err}")
    return best


def latency_doctor(s: Settings, dg: dict, ttfts: dict[str, float]) -> None:
    """Predict time-to-first-audio from YOUR measurements (same model as the README calculator)."""
    if not dg.get("rtt_ms") or not dg.get("tts_ms") or not ttfts:
        return
    model, vlm = min(ttfts.items(), key=lambda kv: kv[1])
    rtt, tts = dg["rtt_ms"], dg["tts_ms"]
    flux = s.turn_detector == "flux"
    start = 150 if flux else s.vad_eager_pause_ms  # Flux eager end-of-turn ~ like a short pause
    asr = 0 if flux else rtt + 40  # Flux hands over the transcript with the turn event
    phrase = 60
    first_audio = start + asr + vlm + phrase + tts
    release = max(260 if flux else s.vad_end_silence_ms, first_audio)
    print("\nLatency doctor (estimate from your measurements; the benchmark gives the real number):")
    for name, val in [
        ("turn detection (early start)", start),
        ("speech-to-text final words", asr),
        (f"vision model first word ({model})", vlm),
        ("first speakable phrase", phrase),
        ("text-to-speech first audio", tts),
    ]:
        print(f"  {name:42s} {val:6.0f} ms")
    verdict = "under" if release < 500 else "over"
    print(f"  => answer audio leaves the server after ~{release:.0f} ms ({verdict} the 500 ms target)")
    if rtt > 120:
        print(f"  Biggest fix: your round trip to the AI services is ~{rtt:.0f} ms; each reply pays it ~3 times."
              " Run the server in the same region as the services (docs/DEPLOY.md).")
    if vlm > 400:
        print("  Next: try faster vision models with --models, keep VLM_REASONING_EFFORT=minimal, VLM_MEDIA_RESOLUTION=low.")
    if not flux:
        print("  Try TURN_DETECTOR=flux: smarter end-of-turn, and no separate speech-to-text round trip.")


async def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated model ids to time (default: VLM_MODEL)")
    ap.add_argument("--groq", action="store_true", help="time Groq (GROQ_API_KEY) instead of the VLM in .env")
    ap.add_argument("--list-models", action="store_true", help="list the Gemini models your Google key can use")
    ap.add_argument("--text-only", action="store_true",
                    help="time a question whose picture is already described (VISION_MODE=describe) instead of an image question")
    args = ap.parse_args()
    if args.list_models:
        await list_gemini_models(s)
        return
    if args.groq or s.vlm_provider == "groq":
        from app.llm import groq_settings

        if not (s.groq_api_key or s.vlm_api_key.startswith("gsk_")):
            print("Put GROQ_API_KEY=gsk_... in .env (free key from console.groq.com)")
            return
        dg = await check_deepgram(s)
        g = s.model_copy(update={"vlm_provider": "groq"})
        print(f"\nGroq, model(s): {args.models or groq_settings(g).vlm_model}")
        models = [m.strip() for m in args.models.split(",") if m.strip()] or [groq_settings(g).vlm_model]
        ttfts = await time_models(g, models, args.text_only)
        latency_doctor(g, dg or {}, ttfts or {})
        if ttfts:
            print("\nTo use it: VLM_PROVIDER=groq in .env (keep GROQ_API_KEY), and GROQ_MODEL=<fastest model above>")
        return

    dg = await check_deepgram(s)
    print()
    if s.vlm_provider == "mock":
        print("VLM_PROVIDER=mock: no vision-model key to check")
        return
    if not s.vlm_api_key:
        print("No VLM_API_KEY set in .env")
        return
    base = await detect_route(s)  # one quick request per route; finds how to call the model with this key
    if base is None:
        return
    models = [m.strip() for m in args.models.split(",") if m.strip()] or [base.vlm_model]
    ttfts = await time_models(base, models, args.text_only)
    latency_doctor(base, dg or {}, ttfts or {})


if __name__ == "__main__":
    asyncio.run(main())
