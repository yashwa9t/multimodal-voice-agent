"""Deepgram Flux turn detection: event mapping (unit) and the full pipeline against a
fake Flux server speaking the real /v2/listen protocol (TurnInfo messages)."""
from __future__ import annotations

import asyncio
import json

from websockets.asyncio.server import serve

from app.bus import EventBus
from app.config import Settings
from app.events import SpeechPaused, SpeechResumed, SpeechStarted, SpeechStopped, TranscriptInterim, UserTranscript
from app.flux import FluxTurnProcessor
from app.vad import EnergyVAD, VADProcessor
from bench.client import BenchClient
from tests.test_pipeline import IMAGES, free_port, running_server, speech

S = Settings(_env_file=None, deepgram_api_key="dg", turn_detector="flux")


def processor():
    bus = EventBus()
    sub = bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechStopped, TranscriptInterim, UserTranscript)
    vad = VADProcessor(bus, EnergyVAD(), S, emit_turns=False)
    vad.last_voiced = (42, 1234.0)
    return FluxTurnProcessor(bus, S, vad), sub


def drain(sub):
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out


def ti(event, text=""):
    return {"type": "TurnInfo", "event": event, "transcript": text, "turn_index": 0}


def test_eager_then_end_commits_the_speculative_reply():
    p, sub = processor()
    for m in [ti("StartOfTurn"), ti("Update", "what color"), ti("EagerEndOfTurn", "what color is this"), ti("EndOfTurn", "What color is this?")]:
        p.handle_message(m)
    ev = drain(sub)
    assert [type(e).__name__ for e in ev] == ["SpeechStarted", "TranscriptInterim", "SpeechPaused", "UserTranscript", "SpeechStopped"]
    assert ev[3].text == "what color is this" and ev[2].last_voiced_seq == 42  # timing comes from the local VAD


def test_resumed_cancels_and_changed_final_transcript_regenerates():
    p, sub = processor()
    for m in [ti("StartOfTurn"), ti("EagerEndOfTurn", "what is"), ti("TurnResumed"), ti("EagerEndOfTurn", "what is this"), ti("EndOfTurn", "what is this red thing")]:
        p.handle_message(m)
    kinds = [type(e).__name__ for e in drain(sub)]
    assert kinds == [
        "SpeechStarted",
        "SpeechPaused", "UserTranscript",  # speculative reply #1
        "SpeechResumed",  # ...thrown away
        "SpeechPaused", "UserTranscript",  # speculative reply #2
        "SpeechPaused", "UserTranscript",  # final words differ -> regenerate from them
        "SpeechStopped",
    ]


def test_shadow_vad_only_reports_barge_in_starts():
    bus = EventBus()
    sub = bus.subscribe(SpeechStarted, SpeechPaused, SpeechStopped)
    vad = VADProcessor(bus, EnergyVAD(), Settings(_env_file=None), emit_turns=False)
    for i, pr in enumerate([0.9] * 6 + [0.0] * 15):
        vad.step(pr, i, i * 32.0)
    assert drain(sub) == [] and vad.last_voiced[0] == 5  # tracked, but silent
    vad.bot_speaking = True
    for i, pr in enumerate([0.9] * 6, start=30):
        vad.step(pr, i, i * 32.0)
    assert [type(e).__name__ for e in drain(sub)] == ["SpeechStarted"]  # barge-in still instant


async def fake_flux(ws):
    """Speaks Flux's protocol: emits turn events after enough audio has arrived."""
    frames = 0
    async for msg in ws:
        if not isinstance(msg, bytes):
            continue
        frames += 1
        if frames == 40:
            await ws.send(json.dumps(ti("StartOfTurn")))
        elif frames == 55:
            await ws.send(json.dumps(ti("EagerEndOfTurn", "what color is this")))
        elif frames == 62:
            await ws.send(json.dumps(ti("EndOfTurn", "what color is this")))


def test_full_pipeline_with_flux(tmp_path):
    async def main():
        port = free_port()
        async with serve(fake_flux, "127.0.0.1", port):
            async with running_server(
                tmp_path, turn_detector="flux", deepgram_api_key="dg", flux_url=f"ws://127.0.0.1:{port}/v2/listen"
            ) as url, BenchClient(url) as c:
                c.image = IMAGES["red_circle.jpg"]
                await asyncio.sleep(0.3)
                c.say(speech(1.2))
                got = await c.wait_for(lambda e: e["type"] == "turn_start", 10)
                assert got, "Flux EndOfTurn should have produced a turn"
                ts = got[1]
                assert ts["user_text"] == "what color is this" and ts["speculative"] is True
                assert await c.wait_audio(ts["turn_id"], 10)
                assert await c.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] == ts["turn_id"], 10)
                assert "red" in c.bot_text(ts["turn_id"])

    asyncio.run(main())


def test_real_flux_sequence_with_empty_updates_opens_exactly_one_turn():
    """Recorded from the real service: empty Updates arrive before StartOfTurn and keep
    coming after EndOfTurn. They must not start turns (that cancelled every reply)."""
    p, sub = processor()
    seq = [ti("Update")] * 4 + [ti("Update", "What"), ti("StartOfTurn", "What color"),
           ti("Update", "What color is the shape"), ti("EagerEndOfTurn", "What color is the shape you can see?"),
           ti("Update", "What color is the shape you can see?"), ti("EndOfTurn", "What color is the shape you can see?")]
    seq += [ti("Update")] * 10
    for m in seq:
        p.handle_message(m)
    names = [type(e).__name__ for e in drain(sub)]
    assert names.count("SpeechStarted") == 1
    assert names.count("SpeechStopped") == 1
    assert names[-1] == "SpeechStopped"  # nothing after the end of the turn
