"""Latency features beyond the pause: starting the reply from the live transcript
(SPECULATE_ON_INTERIM) and speaking at Flux's early end-of-turn (FLUX_COMMIT_ON_EAGER)."""
from __future__ import annotations

import asyncio

from app.bus import EventBus
from app.config import Settings
from app.events import (
    BotAudio,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    SpeechStopped,
    TranscriptInterim,
    TurnCommitted,
    UserTranscript,
)
from app.flux import FluxTurnProcessor
from app.llm import make_llm
from app.orchestrator import Orchestrator, _norm
from app.tts import make_tts
from app.vad import EnergyVAD, VADProcessor
from app.vision import VisualBuffer

S = Settings(_env_file=None, vlm_provider="mock", tts_provider="mock", asr_provider="mock",
             speculate_on_interim=True, mock_llm_ttft_ms=40, mock_tts_ttfb_ms=10)


def make(s: Settings = S):
    bus = EventBus()
    sub = bus.subscribe(TurnCommitted, BotAudio)
    o = Orchestrator(bus, make_llm(s), make_tts(s), VisualBuffer(bus, s), s, set())
    return o, bus, sub


def drain(sub):
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out


async def settle(ms: float = 400):
    await asyncio.sleep(ms / 1000)


def test_norm_ignores_case_and_punctuation():
    assert _norm("What colour is THIS?") == _norm("what colour is this") == "what colour is this"


def test_live_transcript_starts_the_reply_and_the_final_one_confirms_it():
    async def main():
        o, bus, sub = make()
        o.handle(SpeechStarted(utt_id=1, onset_seq=0, onset_t=0.0, barge_in_mode=False))
        o.handle(TranscriptInterim(text="What color"))  # not a finished sentence yet
        assert o.active is None
        o.handle(TranscriptInterim(text="What color is this?"))
        first = o.active
        assert first is not None and first.provisional and first.trace.get("interim_start")
        await settle(150)  # the reply is being generated while we wait for the pause
        o.handle(SpeechPaused(utt_id=1, pause_idx=1, last_voiced_seq=50, last_voiced_t=1000.0))
        o.handle(UserTranscript(utt_id=1, pause_idx=1, text="what color is this", asr_ms=80.0))
        assert o.active is first and not first.provisional and first.trace["interim_adopted"]
        assert first.speech_end_seq == 50 and first.trace["t_last_voiced"] == 1000.0
        o.handle(SpeechStopped(utt_id=1, last_voiced_seq=50, last_voiced_t=1000.0))
        assert first.committed
        await settle()
        ev = drain(sub)
        assert [type(e).__name__ for e in ev][0] == "TurnCommitted"
        assert any(isinstance(e, BotAudio) and e.turn_id == first.id for e in ev)
        assert o.turn_counter == 1  # no second request was needed

    asyncio.run(main())


def test_reply_is_dropped_when_the_user_keeps_talking():
    async def main():
        o, bus, sub = make()
        o.handle(SpeechStarted(utt_id=1, onset_seq=0, onset_t=0.0, barge_in_mode=False))
        o.handle(TranscriptInterim(text="What's this?"))
        first = o.active
        o.handle(TranscriptInterim(text="What's this? And what's behind it"))
        assert first.trace["discarded"] == "live-transcript-changed" and o.active is None
        assert first.id in o.cancelled  # its audio can never reach the user

    asyncio.run(main())


def test_wrong_guess_is_replaced_by_the_final_transcript():
    async def main():
        o, bus, sub = make()
        o.handle(SpeechStarted(utt_id=1, onset_seq=0, onset_t=0.0, barge_in_mode=False))
        o.handle(TranscriptInterim(text="What colour is the cat?"))
        guess = o.active
        o.handle(SpeechPaused(utt_id=1, pause_idx=1, last_voiced_seq=50, last_voiced_t=1000.0))
        o.handle(SpeechStopped(utt_id=1, last_voiced_seq=50, last_voiced_t=1000.0))
        assert not guess.committed  # a guess is never committed before the final words arrive
        o.handle(UserTranscript(utt_id=1, pause_idx=1, text="What colour is the car?", asr_ms=80.0))
        assert guess.trace["discarded"] == "superseded"
        assert o.active.user_text == "What colour is the car?" and o.active.committed
        await settle()
        audio = [e for e in drain(sub) if isinstance(e, BotAudio)]
        assert audio and all(e.turn_id == o.active.id for e in audio)

    asyncio.run(main())


def test_switched_off_by_default():
    async def main():
        o, bus, sub = make(S.model_copy(update={"speculate_on_interim": False}))
        o.handle(SpeechStarted(utt_id=1, onset_seq=0, onset_t=0.0, barge_in_mode=False))
        o.handle(TranscriptInterim(text="What color is this?"))
        assert o.active is None

    asyncio.run(main())


# ------------------------------------------------------------------ Flux: speak at EagerEndOfTurn
def flux(commit_on_eager: bool):
    s = Settings(_env_file=None, deepgram_api_key="dg", turn_detector="flux", flux_commit_on_eager=commit_on_eager)
    bus = EventBus()
    sub = bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechStopped, UserTranscript)
    vad = VADProcessor(bus, EnergyVAD(), s, emit_turns=False)
    return FluxTurnProcessor(bus, s, vad), sub


def ti(event, text=""):
    return {"type": "TurnInfo", "event": event, "transcript": text}


def names(sub):
    return [type(e).__name__ for e in drain(sub)]


def test_flux_commit_on_eager_ends_the_turn_at_the_eager_event():
    p, sub = flux(True)
    for m in [ti("StartOfTurn", "what"), ti("EagerEndOfTurn", "What color is this?")]:
        p.handle_message(m)
    assert names(sub) == ["SpeechStarted", "SpeechPaused", "UserTranscript", "SpeechStopped"]
    p.handle_message(ti("EndOfTurn", "what color is this"))  # same words: already answered
    p.handle_message(ti("Update"))
    assert names(sub) == []


def test_flux_commit_on_eager_user_continues_starts_a_new_utterance():
    p, sub = flux(True)
    for m in [ti("StartOfTurn"), ti("EagerEndOfTurn", "What color")]:
        p.handle_message(m)
    first = drain(sub)
    p.handle_message(ti("TurnResumed", "What color"))
    p.handle_message(ti("EndOfTurn", "What color is the car behind me?"))
    later = drain(sub)
    assert [type(e).__name__ for e in later] == ["SpeechStarted", "SpeechPaused", "UserTranscript", "SpeechStopped"]
    assert later[0].utt_id != first[0].utt_id  # a new utterance: the orchestrator interrupts the early reply
    assert later[2].text == "What color is the car behind me?"


def test_flux_default_waits_for_end_of_turn():
    p, sub = flux(False)
    for m in [ti("StartOfTurn"), ti("EagerEndOfTurn", "What color is this?")]:
        p.handle_message(m)
    assert "SpeechStopped" not in names(sub)
    p.handle_message(ti("EndOfTurn", "What color is this?"))
    assert names(sub) == ["SpeechStopped"]
