"""VISION_MODE=describe: keyframes are described in the background; questions are answered
from the description (text only), and fall back to images whenever the description of the
current view isn't ready."""
from __future__ import annotations

import asyncio

from app.bus import EventBus
from app.config import Settings
from app.describer import SceneDescriber
from app.events import TextInput, now_ms
from app.orchestrator import Orchestrator
from app.tts import make_tts
from app.vision import Keyframe, VisualBuffer

S = Settings(_env_file=None, vlm_provider="mock", tts_provider="mock", asr_provider="mock",
             vision_mode="describe", mock_tts_ttfb_ms=5)


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str, delay_ms: float = 0.0):
        self.reply, self.delay, self.calls = reply, delay_ms, []

    async def stream(self, messages):
        self.calls.append(messages)
        await asyncio.sleep(self.delay / 1000)
        for w in self.reply.split(" "):
            yield w + " "

    async def warmup(self):
        pass

    async def close(self):
        pass


def kf(seq: int) -> Keyframe:
    return Keyframe(seq, now_ms(), b"\xff\xd8", "AAAA", 64, 48, 0.5, "scene-change")


def has_image(messages) -> bool:
    return any(isinstance(m["content"], list) and any(p.get("type") == "image_url" for p in m["content"]) for m in messages)


def test_describer_keeps_the_latest_description_and_cancels_stale_work():
    async def main():
        llm = FakeLLM("A red circle in the centre.", delay_ms=50)
        d = SceneDescriber(S, llm)
        d.on_keyframe(kf(1))
        d.on_keyframe(kf(2))  # newer view arrives before the first description finished
        await asyncio.sleep(0.2)
        assert d.superseded == 1 and d.described == 1
        assert d.captions_for([kf(2)])[0].text == "A red circle in the centre."
        assert d.captions_for([kf(3)]) is None  # newest frame not described yet -> caller uses images
        await d.close()

    asyncio.run(main())


def test_question_is_answered_from_the_description_by_the_fast_model():
    async def main():
        bus = EventBus()
        vision_llm = FakeLLM("A red mug on a desk.")
        answer_llm = FakeLLM("It's red.")
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, vision_llm)
        vision.listeners.append(d.on_keyframe)
        frame = kf(7)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        await asyncio.sleep(0.05)  # described in the background, before the question
        o = Orchestrator(bus, vision_llm, make_tts(S), vision, S, set(), describer=d, answer_llm=answer_llm)
        o.handle(TextInput(text="What colour is the mug?"))
        turn = o.active
        assert turn.llm is answer_llm and not has_image(turn.messages)
        assert "A red mug on a desk." in turn.messages[-1]["content"] and "(current view)" in turn.messages[-1]["content"]
        assert turn.trace["vision_path"] == "description" and turn.trace["image_tokens_sent"] == 0
        await asyncio.sleep(0.1)
        assert answer_llm.calls and len(vision_llm.calls) == 1  # the vision model only described the frame
        await d.close()

    asyncio.run(main())


def test_falls_back_to_images_when_the_current_view_is_not_described():
    async def main():
        bus = EventBus()
        vision_llm = FakeLLM("It's blue.")
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("never used", delay_ms=10_000))  # description still running
        vision.keyframes.append(kf(9))
        o = Orchestrator(bus, vision_llm, make_tts(S), vision, S, set(), describer=d, answer_llm=FakeLLM("x"))
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        assert turn.llm is None and has_image(turn.messages)  # the vision model looks at the picture itself
        assert turn.trace["vision_path"].startswith("images")
        await d.close()

    asyncio.run(main())


def test_answer_model_settings():
    from app.llm import groq_settings, make_answer_llm

    assert make_answer_llm(Settings(_env_file=None, vision_mode="images", answer_provider="groq")) is None
    llama = groq_settings(Settings(_env_file=None, vlm_model="llama-3.1-8b-instant", groq_api_key="gsk_x"))
    assert llama.vlm_reasoning_effort == ""  # non-reasoning models reject the field
    oss = groq_settings(Settings(_env_file=None, vlm_model="openai/gpt-oss-20b", groq_api_key="gsk_x"))
    assert oss.vlm_reasoning_effort == "low"  # GPT-OSS can't switch thinking off; "low" is its minimum
    qwen = groq_settings(Settings(_env_file=None, vlm_model="qwen/qwen3.8-27b", groq_api_key="gsk_x"))
    assert qwen.vlm_reasoning_effort == "none"
    # default Groq answer model is a current one, not the retired llama-3.1-8b-instant
    groq_ans = make_answer_llm(Settings(_env_file=None, vision_mode="describe", answer_provider="groq", groq_api_key="gsk_x"))
    assert groq_ans.s.vlm_model == "qwen/qwen3.8-27b" and groq_ans.s.vlm_reasoning_effort == "none" and groq_ans.s.vlm_base_url.startswith("https://api.groq.com")
    # any OpenAI-compatible service (e.g. Claude) with its own URL and key; the VLM's thinking setting is not inherited
    claude = make_answer_llm(Settings(_env_file=None, vision_mode="describe", answer_provider="openai", vlm_reasoning_effort="minimal",
                                      answer_base_url="https://api.anthropic.com/v1/", answer_api_key="sk-ant-x",
                                      answer_model="claude-haiku-5-5"))
    assert claude.s.vlm_base_url == "https://api.anthropic.com/v1/" and claude.s.vlm_api_key == "sk-ant-x"
    assert claude.s.vlm_model == "claude-haiku-5-5" and claude.s.vlm_reasoning_effort == ""


class FailingLLM(FakeLLM):
    async def stream(self, messages):
        self.calls.append(messages)
        await asyncio.sleep(0.005)
        raise RuntimeError("429 rate limited")
        yield ""  # pragma: no cover  (makes this an async generator)


def _race_setup(describe_ms: float, picture_ms: float):
    """Scene changed right before the question: keyframe 11's description is being written."""
    bus = EventBus()
    describer_llm = FakeLLM("A yellow star in the centre.", delay_ms=describe_ms)
    picture_llm = FakeLLM("I see a star.", delay_ms=picture_ms)  # the vision model answering from the image
    answer_llm = FakeLLM("A yellow star.")
    vision = VisualBuffer(bus, S)
    d = SceneDescriber(S, describer_llm)
    frame = kf(11)
    vision.keyframes.append(frame)
    d.on_keyframe(frame)  # description starts now
    o = Orchestrator(bus, picture_llm, make_tts(S), vision, S, set(), describer=d, answer_llm=answer_llm)
    return o, d, picture_llm, answer_llm


def test_description_being_written_wins_the_race_when_ready_first():
    async def main():
        o, d, picture_llm, answer_llm = _race_setup(describe_ms=60, picture_ms=400)
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        assert turn.race_caption_seq == 11 and turn.trace["vision_path"].startswith("images (racing")
        await asyncio.wait_for(turn.task, 2)
        assert turn.trace["vision_path"].startswith("description")
        assert turn.full_text.strip() == "A yellow star."  # the fast model answered from the description
        assert answer_llm.calls and not has_image(answer_llm.calls[-1])
        assert "A yellow star in the centre." in answer_llm.calls[-1][-1]["content"]
        assert 40 <= turn.trace["description_wait_ms"] < 300
        await d.close()

    asyncio.run(main())


def test_picture_keeps_answering_when_it_is_faster_than_the_description():
    async def main():
        o, d, picture_llm, answer_llm = _race_setup(describe_ms=1000, picture_ms=50)
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        await asyncio.wait_for(turn.task, 2)
        assert turn.full_text.strip() == "I see a star."  # the request already running was kept
        assert turn.trace["vision_path"] == "images (description not ready)"
        assert len(picture_llm.calls) == 1 and has_image(picture_llm.calls[0]) and not answer_llm.calls
        await d.close()

    asyncio.run(main())


def test_vision_model_answers_if_the_fast_model_fails():
    async def main():
        bus = EventBus()
        vision_llm = FakeLLM("It's red.")
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("A red mug on a desk."))
        frame = kf(5)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        await asyncio.sleep(0.05)  # described before the question
        failing = FailingLLM("x")
        o = Orchestrator(bus, vision_llm, make_tts(S), vision, S, set(), describer=d, answer_llm=failing)
        o.handle(TextInput(text="What colour is the mug?"))
        turn = o.active
        await asyncio.wait_for(turn.task, 2)
        assert failing.calls and turn.error is None
        assert turn.full_text.strip() == "It's red."  # answered from the picture instead
        assert turn.trace["vision_path"] == "images (fast model failed)" and "429" in turn.trace["answer_fallback"]
        assert has_image(vision_llm.calls[-1])
        await d.close()

    asyncio.run(main())


def test_barge_in_during_the_race_cancels_both_requests():
    async def main():
        o, d, picture_llm, answer_llm = _race_setup(describe_ms=5000, picture_ms=5000)
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        await asyncio.sleep(0.05)
        turn.task.cancel()
        await asyncio.gather(turn.task, return_exceptions=True)
        assert turn.task.cancelled() and not answer_llm.calls
        await d.close()

    asyncio.run(main())


def test_description_saves_the_turn_if_the_picture_request_fails():
    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("A yellow star in the centre.", delay_ms=60))
        frame = kf(12)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        answer_llm = FakeLLM("A yellow star.")
        o = Orchestrator(bus, FailingLLM("x"), make_tts(S), vision, S, set(), describer=d, answer_llm=answer_llm)
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        await asyncio.wait_for(turn.task, 2)
        assert turn.error is None and turn.full_text.strip() == "A yellow star."
        await d.close()

    asyncio.run(main())


def test_a_key_is_never_sent_to_a_service_it_does_not_belong_to():
    from app.config import config_warnings
    from app.llm import groq_settings, make_answer_llm

    google_key = "AQ.google-key"
    # no Groq key: the Google key must NOT become the Groq key
    s = Settings(_env_file=None, vision_mode="describe", answer_provider="groq", vlm_api_key=google_key)
    assert groq_settings(s).vlm_api_key == ""
    assert make_answer_llm(s) is None  # the vision model answers instead
    assert any("GROQ_API_KEY" in w for w in config_warnings(s))
    # a Groq key put in VLM_API_KEY is still accepted for Groq
    assert groq_settings(Settings(_env_file=None, vlm_api_key="gsk_abc")).vlm_api_key == "gsk_abc"
    # another service's URL without its own key: don't send the vision model's key there
    s = Settings(_env_file=None, vision_mode="describe", answer_provider="openai", vlm_api_key=google_key,
                 answer_base_url="https://api.anthropic.com/v1/", answer_model="claude-haiku-5-5")
    assert make_answer_llm(s) is None
    # with a Groq key: the answer model gets a small token budget
    ok = make_answer_llm(Settings(_env_file=None, vision_mode="describe", answer_provider="groq", groq_api_key="gsk_x"))
    assert ok.s.vlm_api_key == "gsk_x" and ok.s.vlm_max_tokens == 120


def test_rate_limit_retries_are_recorded_per_turn():
    class RetryingLLM(FakeLLM):
        async def stream(self, messages):
            self.retries = getattr(self, "retries", 0) + 1  # like OpenAICompatLLM after a 429
            async for d in super().stream(messages):
                yield d

    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("A red mug."))
        frame = kf(3)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        await asyncio.sleep(0.05)
        answer = RetryingLLM("It's red.")
        o = Orchestrator(bus, FakeLLM("x"), make_tts(S), vision, S, set(), describer=d, answer_llm=answer)
        o.handle(TextInput(text="What colour is the mug?"))
        turn = o.active
        await asyncio.wait_for(turn.task, 2)
        assert turn.trace["llm_retries"] == 1
        await d.close()

    asyncio.run(main())


def test_reply_started_early_is_restarted_when_the_scene_changes_before_it_is_confirmed():
    from app.events import SpeechPaused, SpeechStarted, SpeechStopped, UserTranscript

    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        vision.keyframes.append(kf(1))  # green triangle
        llm = FakeLLM("A green triangle.", delay_ms=30)
        o = Orchestrator(bus, llm, make_tts(S), vision, S, set())
        t = now_ms()
        o.handle(SpeechStarted(utt_id=1, onset_seq=0, onset_t=t, barge_in_mode=False))
        o.handle(SpeechPaused(utt_id=1, pause_idx=1, last_voiced_seq=40, last_voiced_t=t))
        o.handle(UserTranscript(utt_id=1, pause_idx=1, text="What do you see right now?", asr_ms=0.0))
        old = o.active
        assert old is not None and not old.committed and old.frames[-1].seq == 1
        # the scene changes (yellow star) while the user is still finishing the sentence
        vision.keyframes.append(kf(2))
        o._on_keyframe(vision.keyframes[-1])
        await asyncio.sleep(0)  # the restart is scheduled with call_soon
        new = o.active
        assert new is not old and old.trace["discarded"] == "scene-changed"
        assert new.frames[-1].seq == 2 and new.user_text == old.user_text and new.trace["restarted_for_new_view"]
        o.handle(SpeechStopped(utt_id=1, last_voiced_seq=40, last_voiced_t=t))
        assert new.committed  # the restarted reply is the one that gets spoken

    asyncio.run(main())


def test_confirmed_reply_is_not_restarted_by_a_later_scene_change():
    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        vision.keyframes.append(kf(1))
        o = Orchestrator(bus, FakeLLM("A green triangle.", delay_ms=30), make_tts(S), vision, S, set())
        o.handle(TextInput(text="What do you see?"))  # typed: committed at once
        turn = o.active
        vision.keyframes.append(kf(2))
        o._on_keyframe(vision.keyframes[-1])
        await asyncio.sleep(0)
        assert o.active is turn and "discarded" not in turn.trace

    asyncio.run(main())


def test_rate_limited_fast_model_fails_fast_and_is_paused():
    from app.llm.openai_compat import LLMError

    class RateLimitedLLM(FakeLLM):
        async def stream(self, messages):
            self.calls.append(messages)
            raise LLMError("VLM request failed (429): rate limit", 429, retry_after=5)
            yield ""  # pragma: no cover

    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("A red mug on a desk."))
        frame = kf(4)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        await asyncio.sleep(0.05)
        fast = RateLimitedLLM("x")
        o = Orchestrator(bus, FakeLLM("It's red."), make_tts(S), vision, S, set(), describer=d, answer_llm=fast)
        o.handle(TextInput(text="What colour is the mug?"))
        first = o.active
        await asyncio.wait_for(first.task, 2)
        assert first.full_text.strip() == "It's red." and first.trace["answer_paused_s"] == 5
        assert o.answer_paused_until > now_ms()
        o.handle(TextInput(text="And now?"))  # within the pause: straight to the picture, no wasted request
        second = o.active
        assert second.trace["vision_path"].startswith("images (fast model paused")
        await asyncio.wait_for(second.task, 2)
        assert len(fast.calls) == 1
        await d.close()

    asyncio.run(main())


def test_every_picture_is_labelled_and_the_current_view_is_last():
    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        o = Orchestrator(bus, FakeLLM("x"), make_tts(S), vision, S, set())
        msgs = o._build_messages("What do you see?", [kf(1), kf(2)])
        parts = msgs[-1]["content"]
        kinds = [p["type"] for p in parts]
        assert kinds == ["text", "image_url", "text", "image_url", "text"]
        assert parts[0]["text"].startswith("[Earlier view") and parts[2]["text"].startswith("[CURRENT VIEW")
        assert parts[-1]["text"] == "What do you see?"

    asyncio.run(main())


def test_no_race_without_a_fast_answer_model():
    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        d = SceneDescriber(S, FakeLLM("A yellow star.", delay_ms=60))
        frame = kf(13)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        o = Orchestrator(bus, FakeLLM("I see a star.", delay_ms=10), make_tts(S), vision, S, set(), describer=d)
        o.handle(TextInput(text="What do you see right now?"))
        turn = o.active
        assert turn.race_caption_seq is None and turn.trace["vision_path"] == "images (description not ready)"
        await asyncio.wait_for(turn.task, 2)
        assert turn.full_text.strip() == "I see a star."
        await d.close()

    asyncio.run(main())


def _described_scene(answer_reply: str, vision_reply: str = "It says EXIT 24.", **settings):
    async def setup():
        bus = EventBus()
        s = Settings(_env_file=None, **{**S.model_dump(), **settings}) if settings else S
        vision = VisualBuffer(bus, s)
        d = SceneDescriber(s, FakeLLM("A white sign on a grey wall."))
        frame = kf(21)
        vision.keyframes.append(frame)
        d.on_keyframe(frame)
        await asyncio.sleep(0.05)  # described before the question
        vision_llm, fast = FakeLLM(vision_reply), FakeLLM(answer_reply)
        o = Orchestrator(bus, vision_llm, make_tts(s), vision, s, set(), describer=d, answer_llm=fast)
        return o, d, vision_llm, fast

    return setup


def test_look_again_sends_the_picture_when_the_description_lacks_the_detail():
    async def main():
        o, d, vision_llm, fast = await _described_scene("LOOK")()
        o.handle(TextInput(text="What is written in the small print on the sign?"))
        turn = o.active
        assert "reply with only the word LOOK" in fast_prompt(turn)
        await asyncio.wait_for(turn.task, 2)
        assert turn.trace["escalated"] and turn.trace["vision_path"] == "images (description lacked the detail)"
        assert turn.full_text.strip() == "It says EXIT 24."  # LOOK itself is never spoken
        assert has_image(vision_llm.calls[-1])
        await d.close()

    def fast_prompt(turn):
        return turn.messages[-1]["content"]

    asyncio.run(main())


def test_look_followed_by_words_also_escalates_and_normal_answers_pass_through():
    async def run(reply):
        o, d, vision_llm, fast = await _described_scene(reply)()
        o.handle(TextInput(text="What does the sign say?"))
        turn = o.active
        await asyncio.wait_for(turn.task, 2)
        await d.close()
        return turn, vision_llm

    async def main():
        turn, vision_llm = await run("LOOK. The description does not say.")
        assert turn.trace.get("escalated") and turn.full_text.strip() == "It says EXIT 24."
        for normal in ("Look at the sign: it is grey.", "Grey.", "The sign is white."):
            turn, vision_llm = await run(normal)
            assert not turn.trace.get("escalated") and not vision_llm.calls, normal
            assert turn.full_text.strip() == normal  # nothing lost while the first characters were held

    asyncio.run(main())


def test_no_look_instruction_without_a_fast_model_or_when_switched_off():
    async def main():
        bus = EventBus()
        vision = VisualBuffer(bus, S)
        o = Orchestrator(bus, FakeLLM("x"), make_tts(S), vision, S, set())  # no fast model: nothing to escalate to
        msgs = o._build_messages("What is this?", [], [type("C", (), {"kf_t": now_ms(), "text": "A cup."})()])
        assert "LOOK" not in msgs[-1]["content"]
        o2, d, vision_llm, fast = await _described_scene("LOOK", describe_escalate=False)()
        o2.handle(TextInput(text="What is this?"))
        turn = o2.active
        assert "LOOK" not in turn.messages[-1]["content"]
        await asyncio.wait_for(turn.task, 2)
        await d.close()

    asyncio.run(main())
