"""End-to-end tests over a real WebSocket, with offline mock providers.

They exercise the real server code paths: transport, energy VAD, turn-taking,
speculative generation, keyframe selection, chunking, streaming audio,
barge-in and metrics.
"""
from __future__ import annotations

import asyncio
import contextlib
import socket

import numpy as np
import uvicorn

from app.audio import float32_to_pcm16
from app.config import Settings
from app.main import create_app
from bench.assets import make_images, synthetic_speech, to_jpeg
from bench.client import BenchClient

IMAGES = {k: to_jpeg(v) for k, v in make_images().items()}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def running_server(tmp_path, **overrides):
    s = Settings(
        _env_file=None,
        asr_provider="mock",
        vlm_provider="mock",
        tts_provider="mock",
        vad_provider="energy",
        metrics_dir=str(tmp_path),
        log_level="WARNING",
        **overrides,
    )
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(s), host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        yield f"ws://127.0.0.1:{port}/ws"
    finally:
        server.should_exit = True
        await task


def speech(seconds: float, seed: int = 0) -> bytes:
    return float32_to_pcm16(synthetic_speech(seconds, seed=seed))


def test_full_turn(tmp_path):
    async def main():
        async with running_server(tmp_path) as url, BenchClient(url) as c:
            c.image = IMAGES["red_circle.jpg"]
            await asyncio.sleep(0.8)
            c.say(speech(1.2))
            got = await c.wait_for(lambda e: e["type"] == "turn_start", 10)
            assert got, "no turn started"
            ts = got[1]
            assert ts["speculative"] is True  # generation started before end-of-turn was confirmed
            assert ts["frames"] >= 1
            t_first = await c.wait_audio(ts["turn_id"], 10)
            assert t_first is not None
            ttfab = t_first - c.sent_audio[ts["speech_end_seq"]]
            assert 0 < ttfab < 2000
            assert await c.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] == ts["turn_id"], 10)
            assert "red" in c.bot_text(ts["turn_id"])  # the model saw the right frame
            m = await c.wait_for(lambda e: e["type"] == "metrics" and e.get("ttfab_server_ms") is not None, 5)
            assert m and m[1]["llm_ttft_ms"] > 0 and m[1]["tts_ttfb_ms"] > 0

    asyncio.run(main())


def test_barge_in_cancels_fast(tmp_path):
    async def main():
        async with running_server(tmp_path) as url, BenchClient(url) as c:
            c.image = IMAGES["blue_square.jpg"]
            await asyncio.sleep(0.6)
            c.say(speech(1.0))
            ts = (await c.wait_for(lambda e: e["type"] == "turn_start", 10))[1]
            tid = ts["turn_id"]
            assert await c.wait_audio(tid, 10)
            await asyncio.sleep(0.3)  # the bot is talking
            c.say(speech(1.0, seed=7))  # user interrupts
            got = await c.wait_for(lambda e: e["type"] == "interrupt" and e["turn_id"] == tid, 5)
            assert got, "bot was not interrupted"
            await c.send_json({"type": "playback_stopped", "turn_id": tid, "client_stop_ms": 1})
            m = await c.wait_for(lambda e: e["type"] == "metrics" and e["turn_id"] == tid and e.get("barge_cancel_ms") is not None, 5)
            assert m, "no barge-in metrics"
            assert m[1]["barge_cancel_ms"] < 150, m[1]
            # the interruption is answered as a new turn
            assert await c.wait_for(lambda e: e["type"] == "turn_start" and e["turn_id"] > tid, 10)

    asyncio.run(main())


def test_speculative_turn_discarded_when_user_resumes(tmp_path):
    async def main():
        async with running_server(tmp_path) as url, BenchClient(url) as c:
            c.image = IMAGES["red_circle.jpg"]
            await asyncio.sleep(0.6)
            gap = np.zeros(int(16000 * 0.22), dtype=np.float32)  # longer than eager pause, shorter than end-of-turn
            pcm = float32_to_pcm16(np.concatenate([synthetic_speech(0.8), gap, synthetic_speech(0.8, seed=3)]))
            c.say(pcm)
            got = await c.wait_for(lambda e: e["type"] == "turn_start", 10)
            assert got
            await asyncio.sleep(1.0)
            starts = [e for _, e in c.events if e["type"] == "turn_start"]
            assert len(starts) == 1, "the pause must not have produced a separate reply"
            assert got[1]["turn_id"] >= 2, "a speculative turn should have been started and discarded"
            pauses = [e for _, e in c.events if e["type"] == "vad" and e["state"] == "paused"]
            assert len(pauses) >= 2

    asyncio.run(main())


def test_text_input_and_realtime_scene_change(tmp_path):
    async def main():
        async with running_server(tmp_path) as url, BenchClient(url, video_fps=5) as c:
            c.image = IMAGES["green_triangle.jpg"]
            await asyncio.sleep(1.0)
            c.image = IMAGES["yellow_star.jpg"]  # scene changes just before the question
            await asyncio.sleep(0.25)
            await c.send_json({"type": "text_input", "text": "what do you see now?"})
            ts = (await c.wait_for(lambda e: e["type"] == "turn_start", 10))[1]
            assert await c.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] == ts["turn_id"], 10)
            assert "yellow" in c.bot_text(ts["turn_id"])

    asyncio.run(main())


def test_acknowledgment_plays_first_and_is_measured_separately(tmp_path):
    async def main():
        # slow "model" (700 ms to first token) so the answer is clearly not ready at end of turn
        async with running_server(tmp_path, ack_enabled=True, mock_llm_ttft_ms=700) as url, BenchClient(url) as c:
            c.image = IMAGES["red_circle.jpg"]
            await asyncio.sleep(0.6)
            c.say(speech(1.0))
            ts = (await c.wait_for(lambda e: e["type"] == "turn_start", 10))[1]
            tid = ts["turn_id"]
            assert await c.wait_audio(tid, 10)
            assert c.first_sound[tid] < c.first_audio[tid] - 200  # "Hmm." long before the answer
            assert await c.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] == tid, 10)
            assert "red" in c.bot_text(tid)  # the acknowledgment never pollutes the answer text
            m = await c.wait_for(
                lambda e: e["type"] == "metrics" and e["turn_id"] == tid and e.get("ttfab_server_ms") is not None, 5
            )
            assert m and m[1]["first_sound_server_ms"] < m[1]["ttfab_server_ms"]

    asyncio.run(main())
