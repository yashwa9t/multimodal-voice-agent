"""The real provider clients (Deepgram ASR/TTS, OpenAI-compatible VLM) tested
against local fake servers that speak the same wire protocols, so the
network code paths are verified without API keys."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from websockets.asyncio.server import serve

from app.asr.deepgram import DeepgramStreamingASR
from app.config import Settings
from app.llm.gemini_native import GeminiNativeLLM, to_gemini
from app.llm.openai_compat import LLMError, OpenAICompatLLM
from app.tts.http_streaming import DeepgramTTS


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


SETTINGS = Settings(_env_file=None, deepgram_api_key="dg-key", vlm_api_key="vlm-key", vlm_model="test-model")
PCM_CHUNKS = [bytes([i % 256]) * 4801 for i in range(8)]  # odd sizes: tests 16-bit alignment
WAV_HEADER = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\xff\xff\xff\xff"
seen: dict = {}


def fake_http_app() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/speak")
    async def speak(request: Request):
        seen["tts_auth"] = request.headers.get("authorization")
        seen["tts_body"] = await request.json()

        async def gen():
            yield WAV_HEADER
            for c in PCM_CHUNKS:
                await asyncio.sleep(0.02)
                yield c

        return StreamingResponse(gen(), media_type="audio/wav")

    @app.post("/v1beta/models/{model_action}")
    async def gemini_native(model_action: str, request: Request):
        seen["gemini_path"] = model_action
        seen["gemini_query"] = str(request.url.query)
        seen["gemini_key"] = request.headers.get("x-goog-api-key")
        seen["gemini_body"] = await request.json()
        events = [
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "hmm, a circle", "thought": True}]}}]},
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "The shape "}]}}]},
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "is red."}]}, "finishReason": "STOP"}]},
        ]

        async def gen():
            for e in events:
                await asyncio.sleep(0.01)
                yield f"data: {json.dumps(e)}\r\n\r\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        seen["llm_auth"] = request.headers.get("authorization")
        seen["llm_goog_key"] = request.headers.get("x-goog-api-key")
        seen["llm_body"] = body
        if body["model"] == "bad-model":
            return JSONResponse({"error": {"message": "model not found"}}, status_code=400)
        if body["model"] == "no-temp-model":  # like Claude: refuses the temperature field
            seen["no_temp_calls"] = seen.get("no_temp_calls", 0) + 1
            if "temperature" in body:
                return JSONResponse({"error": {"message": "`temperature` is deprecated for this model."}}, status_code=400)
        if body["model"] == "busy-model":  # rate-limited on the first call only
            seen["busy_calls"] = seen.get("busy_calls", 0) + 1
            if seen["busy_calls"] == 1:
                return JSONResponse({"error": {"message": "RESOURCE_EXHAUSTED"}}, status_code=429)
        delay = 0.1 if body["model"] == "slow-model" else 0.005
        words = ["The ", "shape ", "is ", "red."] * (15 if body["model"] == "slow-model" else 1)

        async def gen():
            for w in words:
                await asyncio.sleep(delay)
                yield f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


@contextlib.asynccontextmanager
async def fake_http():
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(fake_http_app(), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def fake_deepgram_listen(ws):
    seen["asr_auth"] = ws.request.headers.get("Authorization")
    n = 0
    async for msg in ws:
        if isinstance(msg, bytes):
            n += 1
            if n % 5 == 0:
                await ws.send(json.dumps({"type": "Results", "is_final": False, "channel": {"alternatives": [{"transcript": "hello wor"}]}}))
        else:
            d = json.loads(msg)
            if d["type"] == "Finalize":
                await asyncio.sleep(0.03)
                await ws.send(json.dumps({"type": "Results", "is_final": True, "from_finalize": True, "channel": {"alternatives": [{"transcript": "hello world"}]}}))
            elif d["type"] == "CloseStream":
                await ws.close()


def test_deepgram_asr_finalize():
    async def main():
        port = free_port()
        async with serve(fake_deepgram_listen, "127.0.0.1", port):
            asr = DeepgramStreamingASR(SETTINGS)
            asr.url = f"ws://127.0.0.1:{port}/v1/listen"
            interims = []
            asr.on_interim = interims.append
            await asr.start()
            asr.begin_utterance()
            for _ in range(20):
                await asr.send_audio(bytes(1024))
            await asyncio.sleep(0.1)
            t0 = time.perf_counter()
            text = await asr.finalize(1.0)
            assert text == "hello world"
            assert (time.perf_counter() - t0) < 0.3  # returned on from_finalize, not on the timeout
            assert "hello wor" in interims
            assert seen["asr_auth"] == "Token dg-key"
            await asr.close()

    asyncio.run(main())


def test_deepgram_tts_streams_and_strips_wav_header():
    async def main():
        async with fake_http() as base:
            tts = DeepgramTTS(SETTINGS)
            tts.url = f"{base}/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=24000&container=wav"

            async def chunks():
                yield "Hello there."

            t0 = time.perf_counter()
            out, first = [], None
            async for pcm in tts.synthesize(chunks()):
                first = first or time.perf_counter() - t0
                assert len(pcm) % 2 == 0
                out.append(pcm)
            total = time.perf_counter() - t0
            audio = b"".join(out)
            expected = b"".join(PCM_CHUNKS)
            assert audio == expected[: len(expected) - len(expected) % 2]
            assert first < total / 2  # streamed: first audio long before the end
            assert seen["tts_body"] == {"text": "Hello there."}
            assert seen["tts_auth"] == "Token dg-key"
            await tts.close()

    asyncio.run(main())


def test_openai_compatible_vlm_stream_error_and_cancel():
    async def main():
        async with fake_http() as base:
            llm = OpenAICompatLLM(SETTINGS.model_copy(update={"vlm_base_url": f"{base}/v1/"}))
            msgs = [{"role": "user", "content": [{"type": "text", "text": "what color?"}]}]
            text = "".join([t async for t in llm.stream(msgs)])
            assert text == "The shape is red."
            body = seen["llm_body"]
            assert body["stream"] is True and body["model"] == "test-model" and body["reasoning_effort"] == "minimal"
            assert seen["llm_auth"] == "Bearer vlm-key"

            llm.s = llm.s.model_copy(update={"vlm_model": "bad-model"})
            try:
                _ = [t async for t in llm.stream(msgs)]
                raise AssertionError("expected LLMError")
            except LLMError as e:
                assert "400" in str(e) and "model not found" in str(e)

            # barge-in: cancelling a streaming request must be near-instant
            llm.s = llm.s.model_copy(update={"vlm_model": "slow-model"})

            async def consume():
                async for _ in llm.stream(msgs):
                    pass

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.35)
            t0 = time.perf_counter()
            task.cancel()
            await asyncio.wait([task])
            assert (time.perf_counter() - t0) * 1000 < 50
            await llm.close()

    asyncio.run(main())


def test_gemini_native_route_and_message_conversion():
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "follow-up without reply"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}, {"type": "text", "text": "what color?"}]},
    ]
    system, contents = to_gemini(msgs)
    assert system == "Be brief."
    assert [c["role"] for c in contents] == ["user", "model", "user"]  # consecutive user turns merged
    assert contents[-1]["parts"][1] == {"inlineData": {"mimeType": "image/jpeg", "data": "QUJD"}}

    async def main():
        async with fake_http() as base:
            llm = GeminiNativeLLM(SETTINGS.model_copy(update={"gemini_native_base_url": f"{base}/v1beta"}))
            text = "".join([t async for t in llm.stream(msgs)])
            assert text == "The shape is red."  # the "thought" part is skipped
            assert seen["gemini_path"] == "test-model:streamGenerateContent"
            assert seen["gemini_query"] == "alt=sse"  # key travels in a header, never in the URL
            assert seen["gemini_key"] == "vlm-key"
            body = seen["gemini_body"]
            assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
            assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
            assert body["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_LOW"
            await llm.close()

            # OpenAI-compatible route with Google's header instead of Bearer
            llm2 = OpenAICompatLLM(SETTINGS.model_copy(update={"vlm_base_url": f"{base}/v1/", "vlm_auth_header": "x-goog-api-key"}))
            assert "".join([t async for t in llm2.stream(msgs[:2])]) == "The shape is red."
            assert seen["llm_goog_key"] == "vlm-key" and seen["llm_auth"] is None
            await llm2.close()

    asyncio.run(main())


def test_rate_limited_request_is_retried():
    async def main():
        async with fake_http() as base:
            llm = OpenAICompatLLM(SETTINGS.model_copy(update={"vlm_base_url": f"{base}/v1/", "vlm_model": "busy-model"}))
            msgs = [{"role": "user", "content": "hi"}]
            assert "".join([t async for t in llm.stream(msgs)]) == "The shape is red."
            assert seen["busy_calls"] == 2  # 429 once, then success
            await llm.close()

    asyncio.run(main())


def test_tts_uses_an_idle_connection_and_avoids_a_just_cancelled_one():
    async def chunks(*texts):
        for x in texts:
            yield x

    async def main():
        async with fake_http() as base:
            tts = DeepgramTTS(SETTINGS)
            tts.url = f"{base}/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=24000&container=wav"
            assert len(tts.clients) == 2

            # a reply that is thrown away mid-stream (cancelled)...
            async def consume_and_get_cancelled():
                async for _ in tts.synthesize(chunks("first reply")):
                    await asyncio.sleep(10)

            task = asyncio.create_task(consume_and_get_cancelled())
            await asyncio.sleep(0.15)
            busy = tts.picks[-1]
            # ...while it runs, a new reply takes the *other* connection
            pcm = b"".join([b async for b in tts.synthesize(chunks("second reply"))])
            assert pcm and tts.picks[-1] != busy
            task.cancel()
            await asyncio.wait([task])
            # right after the cancel, the next reply still avoids that connection
            _ = [b async for b in tts.synthesize(chunks("third reply"))]
            assert tts.picks[-1] != busy
            await tts.close()

    asyncio.run(main())


def test_refused_optional_field_is_dropped_and_remembered():
    async def main():
        async with fake_http() as base:
            s = SETTINGS.model_copy(update={"vlm_base_url": f"{base}/v1/", "vlm_model": "no-temp-model"})
            msgs = [{"role": "user", "content": "hi"}]
            llm = OpenAICompatLLM(s)
            assert "".join([t async for t in llm.stream(msgs)]) == "The shape is red."
            assert seen["no_temp_calls"] == 2 and "temperature" not in seen["llm_body"]
            await llm.close()
            llm2 = OpenAICompatLLM(s)  # a new client for the same model doesn't pay the extra request again
            assert "".join([t async for t in llm2.stream(msgs)]) == "The shape is red."
            assert seen["no_temp_calls"] == 3
            await llm2.close()

    asyncio.run(main())


def test_fail_fast_client_still_drops_refused_fields_and_raises_429_at_once():
    async def main():
        async with fake_http() as base:
            msgs = [{"role": "user", "content": "hi"}]
            llm = OpenAICompatLLM(SETTINGS.model_copy(update={"vlm_base_url": f"{base}/v1/", "vlm_model": "no-temp-model-2"}))
            llm.max_retries = 0
            seen["no_temp_calls"] = 0
            llm.s = llm.s.model_copy(update={"vlm_model": "no-temp-model"})
            assert "".join([t async for t in llm.stream(msgs)]) == "The shape is red."  # 400 -> drop field -> ok
            seen["busy_calls"] = 0
            llm.s = llm.s.model_copy(update={"vlm_model": "busy-model"})
            try:
                _ = [t async for t in llm.stream(msgs)]
                raise AssertionError("expected LLMError")
            except LLMError as e:
                assert e.status == 429 and seen["busy_calls"] == 1 and llm.retries == 0  # no waiting, no retry
            await llm.close()

    asyncio.run(main())


def test_groq_settings_and_think_filter():
    from app.config import Settings
    from app.llm import groq_settings
    from app.llm.openai_compat import strip_think

    g = groq_settings(Settings(_env_file=None, vlm_provider="groq", groq_api_key="gsk_x", vlm_model="gemini-3.5-flash-lite"))
    assert g.vlm_base_url.startswith("https://api.groq.com/") and g.vlm_api_key == "gsk_x"
    assert g.vlm_model == "qwen/qwen3.8-27b" and g.vlm_reasoning_effort == "none"

    async def run(chunks):
        async def gen():
            for c in chunks:
                yield c
        return "".join([x async for x in strip_think(gen())])

    assert asyncio.run(run(["<thi", "nk>plan the answer</th", "ink>The mug", " is red."])) == "The mug is red."
    assert asyncio.run(run(["2 < 3, so ", "yes."])) == "2 < 3, so yes."
