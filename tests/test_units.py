"""Fast unit tests for the pure logic: chunker, keyframe selector, VAD state machine."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from app.bus import EventBus
from app.chunker import SpeechChunker
from app.config import Settings
from app.events import SpeechPaused, SpeechResumed, SpeechStarted, SpeechStopped
from app.vad import VADProcessor
from app.vision import KeyframeSelector, change_score, compute_features, decode_small


# ------------------------------------------------------------------ chunker
def run_chunker(tokens: list[str]) -> list[str]:
    c = SpeechChunker()
    out = []
    for t in tokens:
        out += c.push(t)
    return out + c.flush()


def test_first_chunk_is_cut_early_at_a_clause():
    chunks = run_chunker(["Sure", ", ", "that ", "is ", "a ", "red ", "mug", ", ", "on ", "your ", "desk", ". ", "It ", "looks ", "full", "."])
    assert chunks[0] == "Sure, that is a red mug,"
    assert chunks[-1].endswith("full.")


def test_decimals_and_abbreviations_are_not_boundaries():
    chunks = run_chunker(["It costs 3.5 dollars, e.g. ", "about ", "two ", "coffees. ", "Dr. Smith agrees. ", "Yes."])
    assert "3.5" in chunks[0]
    assert not any(c.endswith("Dr.") for c in chunks)


def test_long_unpunctuated_first_chunk_is_cut_by_word_count():
    words = [f"w{i} " for i in range(20)]
    c = SpeechChunker(first_max_words=10)
    out = []
    for w in words:
        out += c.push(w)
    assert out and len(out[0].split()) == 10


def test_markdown_and_emoji_are_removed():
    chunks = run_chunker(["**Hello** there 😀. ", "# Next"])
    assert chunks[0] == "Hello there ."
    assert "#" not in chunks[-1]


# ----------------------------------------------------------- keyframe logic
def frame(color=None, shift=0, noise_seed=0, brightness=1.0) -> bytes:
    rng = np.random.default_rng(noise_seed)
    img = Image.new("RGB", (512, 384), (140, 115, 90))
    d = ImageDraw.Draw(img)
    d.rectangle((20 + shift, 20, 120 + shift, 80), fill=(70, 70, 75))
    if color:
        d.ellipse((300, 150, 380, 230), fill=color)
    a = np.asarray(img, dtype=np.float32) * brightness + rng.normal(0, 3, (384, 512, 3))
    b = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=75)
    return b.getvalue()


def feat(jpeg: bytes):
    return compute_features(decode_small(jpeg))


def test_noise_lighting_and_shake_do_not_count_as_change():
    base = feat(frame(noise_seed=1))
    assert change_score(feat(frame(noise_seed=2)), base) < 0.06
    assert change_score(feat(frame(brightness=0.85, noise_seed=3)), base) < 0.06
    assert change_score(feat(frame(shift=4, noise_seed=4)), base) < 0.12


def test_small_new_object_is_a_change():
    assert change_score(feat(frame(color=(200, 30, 30))), feat(frame())) >= 0.12


def test_selector_keeps_one_frame_per_scene():
    sel = KeyframeSelector(0.12, 0.06, 250, 1000)
    kept = []
    for i in range(10):  # static scene, noisy frames
        kept.append(sel.decide(feat(frame(noise_seed=i)), i * 200)[0])
    for i in range(10, 20):  # object appears and stays
        kept.append(sel.decide(feat(frame(color=(30, 60, 210), noise_seed=i)), i * 200)[0])
    # exactly one keyframe per scene; the new scene is kept once it is stable (<= 1 frame later)
    assert sum(kept) == 2 and kept[0] and kept.index(True, 1) in (10, 11)


# --------------------------------------------------------- VAD state machine
class FakeModel:
    name = "fake"

    def reset(self):
        pass


def vad_events(probs: list[float], **overrides) -> list:
    s = Settings(_env_file=None, vad_min_speech_ms=64, vad_eager_pause_ms=160, vad_end_silence_ms=320, **overrides)
    bus = EventBus()
    sub = bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechStopped)
    vad = VADProcessor(bus, FakeModel(), s)
    for i, p in enumerate(probs):
        vad.step(p, i, i * 32.0)
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out


def test_vad_start_pause_stop():
    ev = vad_events([0.0] * 3 + [0.9] * 10 + [0.1] * 12)
    kinds = [type(e).__name__ for e in ev]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechStopped"]
    assert ev[0].onset_seq == 3  # onset = first voiced frame, not the confirmation frame
    assert ev[2].last_voiced_seq == 12


def test_vad_resume_after_pause_cancels_speculation():
    ev = vad_events([0.9] * 6 + [0.1] * 6 + [0.9] * 4 + [0.1] * 12)
    kinds = [type(e).__name__ for e in ev]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechResumed", "SpeechPaused", "SpeechStopped"]


def test_vad_short_blip_is_ignored():
    assert vad_events([0.0, 0.9, 0.0, 0.0, 0.9, 0.0] * 3) == []


def test_config_warnings_catch_common_mistakes():
    from app.config import config_warnings

    assert config_warnings(Settings(_env_file=None, vlm_provider="gemini")) == []
    w = " ".join(config_warnings(Settings(_env_file=None, turn_detector="flux", vad_end_silence_ms=150, vlm_reasoning_effort="high")))
    assert "DEEPGRAM_API_KEY" in w and "cut people off" in w and "thinking" in w


def test_hard_cases_have_images_and_unique_ids():
    from bench.assets import CASES, HARD_CASES, make_images

    imgs = make_images()
    ids = [c["id"] for c in CASES + HARD_CASES]
    assert len(ids) == len(set(ids))  # audio files are named by id
    for c in HARD_CASES:
        assert all(name in imgs for name, _ in c["images"]) and c["expect"]
    order = [c["id"] for c in HARD_CASES]
    assert order.index("memory_ask") == order.index("memory_show") + 1  # asked right after, same conversation
