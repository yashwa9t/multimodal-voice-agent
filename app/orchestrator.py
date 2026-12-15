"""Phases 3 and 4: turn-taking, pipelined inference, barge-in.

Life of a turn
--------------
1. VAD: SpeechPaused (short silence)  -> ASR finalizes -> UserTranscript.
2. We immediately start a *speculative* turn: pick keyframes, call the VLM
   (streaming), cut its output into speakable chunks, stream those into TTS.
   Audio produced while the turn is speculative is held back, not sent.
3. VAD: SpeechStopped (long silence) -> the turn is *committed*: buffered audio
   is flushed to the client at once and the rest streams as it is produced.
   VAD: SpeechResumed (user kept talking) -> the speculative turn is discarded
   silently; nothing was sent, so the user never notices.
   So by the time we are sure the user finished, the model has often
   already started answering: the VAD wait and the model latency overlap.
4. Barge-in: SpeechStarted while a committed turn is generating or its audio is
   still playing -> cancel the LLM and TTS tasks, tell the client to flush its
   audio queue, and record how long all of that took.

Every timestamp of interest is recorded in `turn.trace` and published as a
TurnTraceUpdate, which the MetricsRecorder turns into latency numbers.
"""
from __future__ import annotations

import asyncio
import re
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .audio import pcm_duration_ms
from .bus import EventBus
from .chunker import SpeechChunker
from .config import Settings
from .events import (
    TranscriptInterim,
    BotAudio,
    BotSpeaking,
    BotText,
    ClientMessage,
    ErrorEvent,
    Interrupt,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    SpeechStopped,
    TextInput,
    TurnCommitted,
    TurnEnded,
    TurnTraceUpdate,
    UserTranscript,
    now_ms,
)
from .llm.base import LLMClient
from .tts.base import TTSEngine
from .vision import Keyframe, VisualBuffer

log = logging.getLogger("orchestrator")

def _norm(text: str) -> str:
    """Compare transcripts by their words only (case and punctuation differ between interim and final)."""
    return " ".join("".join(c.lower() if c.isalnum() or c.isspace() or c == "'" else " " for c in text).split())


RACE_MAX_S = 3.0  # describe mode: longest wait for a description that is being written
ANSWER_PAUSE_S = 20.0  # after a rate limit, the fast model is skipped this long (or as long as Retry-After says)
# "Look again": answering from a description, the fast model replies LOOK when the description doesn't
# contain what the question needs; the vision model then answers from the picture itself.
LOOK_INSTRUCTION = ("[If neither these descriptions nor our conversation contain what you need to answer, "
                    "reply with only the word LOOK.]")
LOOK_HOLD_CHARS = 6  # characters held back until we know the reply is not LOOK (costs ~1 token)


def is_look(text: str) -> bool:
    """The fast model's "I need the picture" reply: LOOK (in capitals) at the start, or the bare word."""
    return bool(re.match(r"^\W*LOOK\b", text)) or re.sub(r"[^a-z]", "", text.lower()) == "look"


PLAYBACK_MARGIN_MS = 350.0  # network + client buffering slack when estimating "bot still audible"


@dataclass
class Pending:
    """A pause the VAD reported, waiting for its transcript and/or end-of-turn."""

    utt_id: int
    pause_idx: int
    last_voiced_seq: int
    last_voiced_t: float
    t_pause: float
    stopped: bool = False
    t_stop: float | None = None


@dataclass(eq=False)
class Turn:
    id: int
    utt_id: int | None
    pause_idx: int | None
    user_text: str
    speech_end_seq: int
    speculative: bool
    frames: list[Keyframe] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    llm: LLMClient | None = None  # which model answers this turn (None = the vision model)
    committed: bool = False
    task: asyncio.Task | None = None
    full_text: str = ""
    spoken_chunks: list[str] = field(default_factory=list)
    pending_audio: list[bytes] = field(default_factory=list)
    pending_text: list[str] = field(default_factory=list)
    audio_ms: float = 0.0  # answer audio sent so far
    t_first_audio_out: float | None = None  # first audio of the *answer*
    t_first_sound: float | None = None  # first audio of any kind (acknowledgment or answer)
    sound_ms: float = 0.0  # all audio sent (acknowledgment + answer)
    ack_ms: float = 0.0
    finished: bool = False
    error: str | None = None
    provisional: bool = False  # started from a live (interim) transcript; waiting for the final one
    history_idx: int | None = None
    history_snapshot: list[dict] = field(default_factory=list)  # conversation as it was when the turn started
    race_caption_seq: int | None = None  # describe mode: keyframe whose description is being written right now
    fallback_messages: list[dict] | None = None  # picture request, if the fast text model fails
    trace: dict[str, Any] = field(default_factory=dict)


class Orchestrator:
    def __init__(
        self,
        bus: EventBus,
        llm: LLMClient,
        tts: TTSEngine,
        vision: VisualBuffer,
        s: Settings,
        cancelled_turns: set[int],
        ack=None,
        describer=None,
        answer_llm: LLMClient | None = None,
    ):
        self.bus = bus
        self.llm = llm
        self.tts = tts
        self.describer = describer  # VISION_MODE=describe: background keyframe descriptions
        self.answer_llm = answer_llm  # optional fast text model for answers from descriptions
        self._last_warm = 0.0
        self.vision = vision
        self.s = s
        self.cancelled = cancelled_turns  # shared with the transport writer (drops audio instantly)
        self.ack = ack  # AckLibrary or None
        self.history: list[dict] = []
        self.turn_counter = 0
        self.active: Turn | None = None
        self.pending: Pending | None = None
        self.utt_onsets: dict[int, float] = {}
        self.cur_utt: int | None = None  # utterance currently being spoken (for interim speculation)
        self.speaking_until = 0.0
        self.bot_speaking = False
        self.answer_paused_until = 0.0  # fast answer model rate-limited: answer from the picture until then
        # a new view while a reply is still being prepared makes that reply stale (see _on_keyframe)
        self.vision.listeners.append(self._on_keyframe)

    # ================================================================ loop
    async def run(self) -> None:
        sub = self.bus.subscribe(
            SpeechStarted, SpeechPaused, SpeechResumed, SpeechStopped, UserTranscript, TextInput, ClientMessage,
            TranscriptInterim,
        )
        while True:
            ev = await sub.get(timeout=0.05)
            if ev is not None:
                try:
                    self.handle(ev)
                except Exception:
                    log.exception("orchestrator failed handling %s", type(ev).__name__)
            self._check_playback_done()

    def handle(self, ev) -> None:
        if isinstance(ev, SpeechStarted):
            self.utt_onsets[ev.utt_id] = ev.onset_t
            self.cur_utt = ev.utt_id
            self._warm_connections()
            if self._bot_busy():
                self._barge_in(t_detect=ev.t, t_onset=ev.onset_t)
            elif self.active is not None and not self.active.committed:
                self._discard(self.active, "new-utterance")
            self.pending = None

        elif isinstance(ev, SpeechPaused):
            self.pending = Pending(ev.utt_id, ev.pause_idx, ev.last_voiced_seq, ev.last_voiced_t, ev.t)

        elif isinstance(ev, SpeechResumed):
            if self.active is not None and not self.active.committed and self.active.utt_id == ev.utt_id:
                self._discard(self.active, "user-resumed")
            self.pending = None

        elif isinstance(ev, SpeechStopped):
            p = self.pending
            if p is not None and p.utt_id == ev.utt_id:
                p.stopped, p.t_stop = True, ev.t
                a = self.active
                if a is not None and not a.committed and a.utt_id == p.utt_id and a.pause_idx == p.pause_idx:
                    self._commit(a, ev.t)
                # else: the transcript hasn't arrived yet; it will start an already-committed turn

        elif isinstance(ev, UserTranscript):
            p = self.pending
            if p is None or p.utt_id != ev.utt_id or p.pause_idx != ev.pause_idx:
                return  # stale (user resumed, or a newer pause exists)
            a = self.active
            if a is not None and a.provisional and not a.committed and _norm(a.user_text) == _norm(ev.text):
                self._adopt(a, p, ev)  # the reply started from the live transcript was right: keep it
                return
            if not ev.text.strip():
                if a is not None and a.provisional and not a.committed:
                    self._discard(a, "final-transcript-empty")
                if p.stopped:  # noise / cough: nothing was said
                    self.pending = None
                return
            turn = self._start_turn(ev.text, p, t_transcript=ev.t, asr_ms=ev.asr_ms)
            if p.stopped:
                self._commit(turn, p.t_stop or ev.t)

        elif isinstance(ev, TranscriptInterim):
            self._on_interim(ev)

        elif isinstance(ev, TextInput):
            if self._bot_busy():
                self._barge_in(t_detect=ev.t, t_onset=ev.t)
            elif self.active is not None and not self.active.committed:
                self._discard(self.active, "text-input")
            turn = self._start_turn(ev.text, None, t_transcript=ev.t, asr_ms=0.0)
            self._commit(turn, ev.t)

        elif isinstance(ev, ClientMessage):
            d = ev.data
            if d.get("type") == "restore_history":
                self._restore_history(d.get("turns"))
                return
            if d.get("type") == "playback_ended" and self.active is not None and d.get("turn_id") == self.active.id:
                if self.active.task is not None and self.active.task.done():
                    self.speaking_until = 0.0

    def _restore_history(self, turns) -> None:
        """After a reconnect the browser sends back the conversation so far, so the assistant
        keeps its context. Only accepted for a fresh session, and strictly validated."""
        if self.history or not isinstance(turns, list):
            return
        clean = []
        for t in turns[-2 * self.s.history_turns :]:
            if isinstance(t, dict) and t.get("role") in ("user", "assistant") and isinstance(t.get("text"), str):
                text = t["text"].strip()[:1000]
                if text:
                    clean.append({"role": t["role"], "content": text})
        self.history = clean
        log.info("restored %d history messages after reconnect", len(clean))

    # ===================================================== think while listening
    def _on_interim(self, ev: TranscriptInterim) -> None:
        """Start the reply from the live transcript once it reads like a finished sentence.

        Normally the reply starts at the first pause, after the speech-to-text service has
        returned the *final* words (one more network round trip). If the live transcript
        already ends with ? . or !, we start now. The reply is only spoken if the final
        transcript turns out to be the same (see _adopt); otherwise it is discarded."""
        if not self.s.speculate_on_interim or self.cur_utt is None:
            return
        text = ev.text.strip()
        a = self.active
        if a is not None and a.provisional and not a.committed:
            if _norm(a.user_text) == _norm(text):
                return  # same words (maybe new punctuation): keep going
            self._discard(a, "live-transcript-changed")  # the user kept talking
            a = None
        if not text or text[-1] not in "?.!" or len(_norm(text).split()) < 2:
            return
        if self._bot_busy() or (a is not None and not a.committed):
            return  # the bot is talking, or a reply for this utterance is already running
        p = Pending(self.cur_utt, -1, -1, now_ms(), now_ms())
        turn = self._start_turn(text, p, t_transcript=ev.t, asr_ms=0.0)
        turn.provisional = True
        turn.trace["interim_start"] = True

    def _adopt(self, turn: Turn, p: Pending, ev: UserTranscript) -> None:
        """The final transcript matches the live one the reply was started from."""
        turn.provisional = False
        turn.utt_id, turn.pause_idx, turn.speech_end_seq = p.utt_id, p.pause_idx, p.last_voiced_seq
        turn.trace.update(t_last_voiced=p.last_voiced_t, t_pause=p.t_pause, t_transcript=ev.t,
                          asr_call_ms=round(ev.asr_ms, 1), interim_adopted=True)
        if p.stopped:
            self._commit(turn, p.t_stop or ev.t)
        else:
            self._publish_trace(turn)

    # ======================================================= turn lifecycle
    def _on_keyframe(self, kf: Keyframe) -> None:
        """Called for every new keyframe. A reply that was started early (from the live transcript
        or a pause) but isn't confirmed yet was built from the *previous* view; if the scene has
        changed since, it must not be spoken. It is restarted with the new view. Scheduled with
        call_soon so the describer (another listener) has started on the new keyframe first."""
        a = self.active
        if a is not None and not a.committed and a.frames and kf.seq > a.frames[-1].seq:
            asyncio.get_running_loop().call_soon(self._restart_for_new_view, a, kf.seq)

    def _restart_for_new_view(self, old: Turn, kf_seq: int) -> None:
        if self.active is not old or old.committed or not old.frames or old.frames[-1].seq >= kf_seq:
            return
        p = self.pending
        if p is None or p.utt_id != old.utt_id or p.pause_idx != old.pause_idx:
            # started from the live transcript: same placeholder as _on_interim
            p = Pending(old.utt_id if old.utt_id is not None else (self.cur_utt or 0), -1, old.speech_end_seq,
                        old.trace.get("t_last_voiced") or now_ms(), old.trace.get("t_pause") or now_ms())
        self._discard(old, "scene-changed")
        new = self._start_turn(old.user_text, p, t_transcript=old.trace.get("t_transcript") or now_ms(),
                               asr_ms=old.trace.get("asr_call_ms") or 0.0)
        new.provisional = old.provisional
        new.trace["restarted_for_new_view"] = True
        if old.trace.get("interim_start"):
            new.trace["interim_start"] = True
        if p.stopped:  # end of turn already confirmed while the old reply waited
            self._commit(new, p.t_stop or now_ms())

    def _start_turn(self, text: str, p: Pending | None, t_transcript: float, asr_ms: float) -> Turn:
        if self.active is not None and not self.active.committed:
            self._discard(self.active, "superseded")
        self.turn_counter += 1
        speculative = p is not None and not p.stopped
        turn = Turn(
            id=self.turn_counter,
            utt_id=p.utt_id if p else None,
            pause_idx=p.pause_idx if p else None,
            user_text=text,
            speech_end_seq=p.last_voiced_seq if p else -1,
            speculative=speculative,
        )
        onset = self.utt_onsets.get(p.utt_id) if p else None
        frames, frame_info = self.vision.select_for_turn(onset)
        turn.frames = frames
        # messages are built now, before _commit() adds this question to the history
        turn.history_snapshot = list(self.history[-2 * self.s.history_turns :])
        fast_paused = self.answer_llm is not None and now_ms() < self.answer_paused_until
        captions = self.describer.captions_for(frames) if self.describer is not None and not fast_paused else None
        if captions:
            # describe-ahead: the current view was already put into words; answer from text
            turn.messages = self._build_messages(text, [], captions, turn.history_snapshot)
            turn.llm = self.answer_llm or self.llm
            if turn.llm is not self.llm:
                turn.fallback_messages = self._build_messages(text, frames, history=turn.history_snapshot)
            frame_info = {**frame_info, "vision_path": "description", "image_tokens_sent": 0,
                          "description_age_ms": round(now_ms() - captions[-1].t_ready, 1),
                          "description_ms": round(captions[-1].describe_ms, 1)}
        else:
            turn.messages = self._build_messages(text, frames, history=turn.history_snapshot)
            if fast_paused:
                frame_info = {**frame_info, "vision_path": "images (fast model paused after a rate limit)"}
            elif self.describer is not None:
                # race only with a fast answer model: without one, the description would go to the same
                # vision model as a new request, which isn't faster than the picture request already running
                if (frames and self.s.describe_race and self.answer_llm is not None
                        and self.describer.describing(frames[-1].seq)):
                    # the scene just changed and its description is being written: the picture request
                    # starts now, and the description answers instead if it is ready first
                    turn.race_caption_seq = frames[-1].seq
                    frame_info = {**frame_info, "vision_path": "images (racing the description)"}
                else:
                    frame_info = {**frame_info, "vision_path": "images (description not ready)"}
        turn.trace.update(
            turn_id=turn.id,
            user_text=text,
            source="voice" if p else "text",
            speculative_start=speculative,
            t_last_voiced=p.last_voiced_t if p else t_transcript,
            t_pause=p.t_pause if p else None,
            t_transcript=t_transcript,
            asr_call_ms=round(asr_ms, 1),
            frame_reasons=[f.reason for f in frames],
            **frame_info,
        )
        turn.task = asyncio.create_task(self._run_turn(turn), name=f"turn-{turn.id}")
        turn.task.add_done_callback(lambda _t, turn=turn: self._on_task_done(turn))
        self.active = turn
        self._publish_trace(turn)
        return turn

    def _commit(self, turn: Turn, t_stop: float) -> None:
        if turn.committed:
            return
        turn.committed = True
        turn.trace.update(t_stop=t_stop, t_commit=now_ms())
        self.pending = None
        self.history.append({"role": "user", "content": turn.user_text})
        self.bus.publish(
            TurnCommitted(
                turn_id=turn.id,
                speech_end_seq=turn.speech_end_seq,
                user_text=turn.user_text,
                speculative=turn.speculative,
                n_frames=len(turn.frames),
                vision="description" if turn.trace.get("vision_path") == "description" else "images",
            )
        )
        for txt in turn.pending_text:
            self.bus.publish(BotText(turn_id=turn.id, text=txt))
        turn.pending_text.clear()
        buffered, turn.pending_audio = turn.pending_audio, []
        for pcm in buffered:
            self._emit_audio(turn, pcm)
        if self.ack is not None and self.ack.ready and turn.t_first_audio_out is None:
            asyncio.get_running_loop().call_later(self.s.ack_after_ms / 1000.0, self._maybe_ack, turn)
        self._publish_trace(turn)
        if turn.finished:
            self._finish_committed(turn)

    async def _run_turn(self, turn: Turn) -> None:
        tr = turn.trace
        chunks: asyncio.Queue[str | None] = asyncio.Queue()

        async def produce() -> None:
            chunker = SpeechChunker()
            try:
                tr["t_llm_request"] = now_ms()
                async for delta in self._answer_deltas(turn):
                    if "t_llm_first_token" not in tr:
                        tr["t_llm_first_token"] = now_ms()
                    turn.full_text += delta
                    self._emit_text(turn, delta)
                    for c in chunker.push(delta):
                        self._chunk_ready(turn, c)
                        chunks.put_nowait(c)
                for c in chunker.flush():
                    self._chunk_ready(turn, c)
                    chunks.put_nowait(c)
                tr["t_llm_done"] = now_ms()
            finally:
                chunks.put_nowait(None)  # always unblock the TTS side

        async def chunk_iter():
            while (c := await chunks.get()) is not None:
                turn.spoken_chunks.append(c)
                yield c

        producer = asyncio.create_task(produce())
        try:
            async for pcm in self.tts.synthesize(chunk_iter()):
                if "t_tts_first_audio" not in tr:
                    tr["t_tts_first_audio"] = now_ms()
                    self._publish_trace(turn)
                self._emit_audio(turn, pcm)
            await producer  # re-raises LLM errors
            tr["t_tts_done"] = now_ms()
        finally:
            if not producer.done():
                producer.cancel()

    async def _answer_deltas(self, turn: Turn) -> AsyncIterator[str]:
        """The model's answer, token by token.

        Describe mode adds two things:
        * Race: the scene changed just before the question and its description is still being
          written. The picture request is already running; if the description is ready first,
          the picture request is cancelled and the fast text model answers from the description.
        * Fallback: if the fast text model fails before its first word (rate limit, outage),
          the vision model answers from the picture instead."""
        tr = turn.trace
        clients = [c for c in (self.llm, self.answer_llm) if c is not None]
        before = [getattr(c, "retries", 0) for c in clients]
        try:
            async for delta in self._answer_deltas_inner(turn):
                yield delta
        finally:
            retried = sum(getattr(c, "retries", 0) - b for c, b in zip(clients, before))
            if retried:  # rate-limited (429) or overloaded (503) and retried: adds 0.4-1.2 s
                tr["llm_retries"] = retried

    async def _answer_deltas_inner(self, turn: Turn) -> AsyncIterator[str]:
        tr = turn.trace
        if turn.race_caption_seq is not None and self.describer is not None:
            pic = self.llm.stream(turn.messages)
            t_pic = asyncio.ensure_future(pic.__anext__())
            t_cap = asyncio.ensure_future(self.describer.wait_for(turn.race_caption_seq, RACE_MAX_S))
            t0 = now_ms()
            try:
                await asyncio.wait({t_pic, t_cap}, return_when=asyncio.FIRST_COMPLETED)
            except BaseException:  # cancelled (barge-in / discarded turn)
                for f in (t_pic, t_cap):
                    f.cancel()
                await asyncio.gather(t_pic, t_cap, return_exceptions=True)
                await pic.aclose()
                raise
            caption = t_cap.result() if t_cap.done() and not t_pic.done() and not t_cap.cancelled() else None
            pic_error = t_pic.done() and not t_pic.cancelled() and t_pic.exception() is not None \
                and not isinstance(t_pic.exception(), StopAsyncIteration)
            if pic_error and not t_cap.done():  # the picture request failed: the description may still save the turn
                caption = await t_cap
                if caption is None:
                    raise t_pic.exception()
            if caption is not None:  # the description won: answer from text
                t_pic.cancel()
                await asyncio.gather(t_pic, return_exceptions=True)
                await pic.aclose()
                captions = self.describer.captions_for(turn.frames) or [caption]
                turn.fallback_messages = turn.messages
                turn.messages = self._build_messages(turn.user_text, [], captions, turn.history_snapshot)
                turn.llm = self.answer_llm or self.llm
                tr.update(vision_path="description (ready during the question)", image_tokens_sent=0,
                          description_wait_ms=round(now_ms() - t0, 1), description_ms=round(caption.describe_ms, 1),
                          description_age_ms=round(now_ms() - caption.t_ready, 1), t_llm_request=now_ms())
                self._publish_trace(turn)
            else:  # the picture answers: keep the request that is already running
                t_cap.cancel()
                await asyncio.gather(t_cap, return_exceptions=True)
                tr["vision_path"] = "images (description not ready)"
                try:
                    first = await t_pic
                except StopAsyncIteration:
                    return
                yield first
                async for delta in pic:
                    yield delta
                return

        llm = turn.llm or self.llm
        # look again: only when a separate fast model answers from a description and the picture can be sent instead
        can_look = (self._can_look_again() and llm is not self.llm and turn.fallback_messages is not None
                    and str(tr.get("vision_path", "")).startswith("description"))
        held: str | None = "" if can_look else None  # first characters, held until we know it isn't LOOK
        sent_any = False
        look = False
        stream = llm.stream(turn.messages)
        try:
            async for delta in stream:
                if held is None:
                    sent_any = True
                    yield delta
                    continue
                held += delta
                if len(held.strip()) < LOOK_HOLD_CHARS:
                    continue
                if is_look(held):
                    look = True
                    break
                sent_any = True
                yield held
                held = None
            if held is not None and not look:  # the whole reply was shorter than LOOK_HOLD_CHARS
                if is_look(held):
                    look = True
                elif held:
                    sent_any = True
                    yield held
        except Exception as e:
            if sent_any or llm is self.llm or not turn.fallback_messages:
                raise
            log.warning("fast answer model failed (%s): answering from the picture instead", e)
            status = getattr(e, "status", None)
            if status in (429, 503):  # rate limited / overloaded: skip it for a while instead of failing every turn
                pause = getattr(e, "retry_after", None) or ANSWER_PAUSE_S
                self.answer_paused_until = now_ms() + 1000 * min(pause, 120.0)
                tr["answer_paused_s"] = round(min(pause, 120.0), 1)
            tr.update(answer_fallback=f"{type(e).__name__}: {e}"[:400], vision_path="images (fast model failed)",
                      t_llm_request=now_ms())
            turn.llm = self.llm
            async for delta in self.llm.stream(turn.fallback_messages):
                yield delta
            return
        finally:
            await stream.aclose()  # a `break` (LOOK) leaves the stream open otherwise
        if look:  # the description didn't contain the answer: the vision model looks at the picture
            log.info("the description lacked what the question needs: answering from the picture")
            tr.update(escalated=True, vision_path="images (description lacked the detail)", t_llm_request=now_ms())
            self._publish_trace(turn)
            turn.llm = self.llm
            async for delta in self.llm.stream(turn.fallback_messages):
                yield delta

    def _chunk_ready(self, turn: Turn, chunk: str) -> None:
        if "t_first_chunk" not in turn.trace:
            turn.trace["t_first_chunk"] = now_ms()
            turn.trace["first_chunk_text"] = chunk

    def _on_task_done(self, turn: Turn) -> None:
        if turn.task is None or turn.task.cancelled():
            return
        exc = turn.task.exception()
        if exc is not None:
            turn.error = f"{type(exc).__name__}: {exc}"
            log.error("turn %s failed: %s", turn.id, turn.error)
            self.bus.publish(ErrorEvent(source="turn", message=turn.error))
        turn.finished = True
        turn.trace["t_done"] = now_ms()
        if turn.committed:
            self._finish_committed(turn)

    def _finish_committed(self, turn: Turn) -> None:
        if turn.id in self.cancelled:
            return
        turn.trace["bot_text"] = turn.full_text.strip()
        turn.trace["audio_ms"] = round(turn.audio_ms, 1)
        if turn.full_text.strip() and turn.error is None:
            turn.history_idx = len(self.history)
            self.history.append({"role": "assistant", "content": turn.full_text.strip()})
        self.bus.publish(TurnEnded(turn_id=turn.id, interrupted=False, error=turn.error))
        self._publish_trace(turn)

    def _discard(self, turn: Turn, reason: str) -> None:
        """Throw away an uncommitted (speculative) turn. Nothing was sent to the client."""
        self.cancelled.add(turn.id)
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()
        turn.trace["discarded"] = reason
        self._publish_trace(turn)
        if self.active is turn:
            self.active = None

    # =============================================================== barge-in
    def _bot_busy(self) -> bool:
        t = self.active
        if t is None or not t.committed:
            return False
        return (t.task is not None and not t.task.done()) or now_ms() < self.speaking_until

    def _barge_in(self, t_detect: float, t_onset: float) -> None:
        turn = self.active
        if turn is None:
            return
        self.cancelled.add(turn.id)  # transport drops any queued audio for this turn
        self.bus.publish(Interrupt(turn_id=turn.id))  # client flushes its playback buffer
        running = turn.task is not None and not turn.task.done()
        if running:
            turn.task.cancel()  # stops LLM streaming and TTS synthesis
        turn.trace.update(interrupted=True, t_barge_onset=t_onset, t_barge_detect=t_detect, generation_running=running)

        # Keep only (roughly) what the user actually heard in the conversation history.
        heard = self._heard_text(turn)
        entry = {"role": "assistant", "content": (heard + " [interrupted by the user]").strip()}
        if turn.history_idx is not None:
            self.history[turn.history_idx] = entry
        elif heard:
            self.history.append(entry)

        self.active = None
        self.speaking_until = 0.0
        self._set_bot_speaking(False)
        asyncio.create_task(self._after_cancel(turn, running))

    def _warm_connections(self) -> None:
        """The user just started talking: make sure the model and speech connections are open.

        Servers close idle connections (often after only a few seconds), and reopening one costs
        two extra network round trips, which from far away is ~0.5 s on the critical path.
        Re-warming while the user is still speaking moves that cost off the clock."""
        t = now_ms()
        if t - self._last_warm < 2000:
            return
        self._last_warm = t
        asyncio.create_task(self.tts.warmup())
        asyncio.create_task(self.llm.warmup())
        if self.answer_llm is not None:
            asyncio.create_task(self.answer_llm.warmup())

    async def _after_cancel(self, turn: Turn, running: bool) -> None:
        if running and turn.task is not None:
            await asyncio.wait([turn.task])  # wait for cancellation to complete (doesn't raise)
        turn.trace["t_cancelled"] = now_ms()
        self.bus.publish(TurnEnded(turn_id=turn.id, interrupted=True))
        self._publish_trace(turn)
        # Cancelling may have closed pooled connections: re-open them before the next turn.
        asyncio.create_task(self.tts.warmup())
        asyncio.create_task(self.llm.warmup())

    def _heard_text(self, turn: Turn) -> str:
        if turn.t_first_audio_out is None or turn.audio_ms <= 0:
            return ""
        # the answer starts playing after any acknowledgment clip has finished
        start = max(turn.t_first_audio_out, (turn.t_first_sound or turn.t_first_audio_out) + turn.ack_ms)
        played = max(0.0, now_ms() - start)
        frac = min(1.0, played / turn.audio_ms)
        text = turn.full_text.strip()
        cut = int(len(text) * frac)
        while 0 < cut < len(text) and not text[cut].isspace():
            cut += 1
        return text[:cut].strip()

    def _check_playback_done(self) -> None:
        t = self.active
        if t is None or not t.committed or t.task is None or not t.task.done():
            return
        if now_ms() >= self.speaking_until:
            self.active = None
            self._set_bot_speaking(False)

    # ================================================================ output
    def _emit_text(self, turn: Turn, delta: str) -> None:
        if turn.committed:
            self.bus.publish(BotText(turn_id=turn.id, text=delta))
        else:
            turn.pending_text.append(delta)

    def _emit_audio(self, turn: Turn, pcm: bytes) -> None:
        if turn.id in self.cancelled:
            return
        if not turn.committed:
            turn.pending_audio.append(pcm)  # speculative: hold until end-of-turn is confirmed
            return
        now = now_ms()
        if turn.t_first_audio_out is None:
            turn.t_first_audio_out = now
            turn.trace["t_first_audio_out"] = now
        dur = pcm_duration_ms(pcm, self.tts.sample_rate)
        turn.audio_ms += dur
        self._sound_out(turn, now, dur)
        self.bus.publish(BotAudio(turn_id=turn.id, pcm=pcm))

    def _sound_out(self, turn: Turn, now: float, dur: float) -> None:
        """Book-keeping for anything audible: 'bot speaking' state and its expected end."""
        if turn.t_first_sound is None:
            turn.t_first_sound = now
            self._set_bot_speaking(True)
        turn.sound_ms += dur
        self.speaking_until = turn.t_first_sound + turn.sound_ms + PLAYBACK_MARGIN_MS

    def _maybe_ack(self, turn: Turn) -> None:
        """Play an acknowledgment clip if the answer still has no audio (see app/ack.py)."""
        if turn.id in self.cancelled or self.active is not turn or turn.t_first_sound is not None:
            return
        if turn.finished and not turn.full_text.strip():
            return  # nothing will follow (error/empty answer): don't say "Hmm." into silence
        pcm = self.ack.pick()
        if not pcm:
            return
        now = now_ms()
        dur = pcm_duration_ms(pcm, self.tts.sample_rate)
        turn.ack_ms = dur
        turn.trace.update(t_ack_out=now, ack_ms=round(dur, 1))
        self._sound_out(turn, now, dur)
        self.bus.publish(BotAudio(turn_id=turn.id, pcm=pcm, kind="ack"))
        self._publish_trace(turn)

    def _set_bot_speaking(self, speaking: bool) -> None:
        if speaking != self.bot_speaking:
            self.bot_speaking = speaking
            self.bus.publish(BotSpeaking(speaking=speaking))

    def _publish_trace(self, turn: Turn) -> None:
        self.bus.publish(TurnTraceUpdate(turn_id=turn.id, data=dict(turn.trace)))

    # =============================================================== prompting
    def _can_look_again(self) -> bool:
        """A separate fast model answers from descriptions, and the vision model can be asked instead."""
        return self.s.describe_escalate and self.answer_llm is not None

    def _build_messages(self, user_text: str, frames: list[Keyframe], captions=None, history=None) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": self.s.system_prompt}]
        msgs += self.history[-2 * self.s.history_turns :] if history is None else history
        if captions:
            now = now_ms()
            lines = [f"[Live camera, described {(now - c.kf_t) / 1000:.1f}s ago{' (current view)' if i == len(captions) - 1 else ''}: {c.text}]"
                     for i, c in enumerate(captions)]
            if self._can_look_again():
                lines.append(LOOK_INSTRUCTION)
            msgs.append({"role": "user", "content": "\n".join(lines) + "\n" + user_text})
            return msgs
        content: list[dict] = []
        if frames:
            now = now_ms()
            # Each picture gets its own label right before it. With one label for all of them, a model
            # once described the older of two pictures after the scene had changed.
            for i, f in enumerate(frames):
                age = (now - f.t) / 1000
                current = i == len(frames) - 1
                label = (f"[CURRENT VIEW, live camera, {age:.1f}s ago. Answer about this picture:]" if current
                         else f"[Earlier view, {age:.1f}s ago, for context only:]")
                content.append({"type": "text", "text": label})
                image_url: dict[str, Any] = {"url": f"data:image/jpeg;base64,{f.b64}"}
                if self.s.vlm_image_detail:
                    image_url["detail"] = self.s.vlm_image_detail
                content.append({"type": "image_url", "image_url": image_url})
        content.append({"type": "text", "text": user_text})
        msgs.append({"role": "user", "content": content})
        return msgs
