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
