"""Test assets: images with known content, question audio, synthetic speech."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parent / "data"
W, H = 512, 384

CASES = [
    {"id": "color", "images": [["red_circle.jpg", 0]], "question": "What color is the shape you can see?", "expect": ["red"]},
    {"id": "shape", "images": [["blue_square.jpg", 0]], "question": "What shape is on the screen?", "expect": ["square"]},
    {"id": "digit", "images": [["digit_7.jpg", 0]], "question": "What number am I showing you?", "expect": ["7", "seven"]},
    {"id": "word", "images": [["word_hello.jpg", 0]], "question": "What word is written here?", "expect": ["hello"]},
    {"id": "count", "images": [["three_circles.jpg", 0]], "question": "How many circles can you see?", "expect": ["3", "three"]},
    {
        # The scene changes ~0.6 s before the question ends: tests real-time grounding.
        "id": "scene_change",
        "images": [["green_triangle.jpg", 0], ["yellow_star.jpg", 1.6]],
        "question": "What do you see right now?",
        "expect": ["star", "yellow"],
    },
]
# Harder, more realistic questions (python -m bench.run_latency_bench --hard).
# Order matters for the memory pair: the bench keeps one conversation, so "memory_ask"
# is asked right after "memory_show", while a *different* object is on screen.
HARD_CASES = [
    {"id": "left_right", "images": [["left_red_right_blue.jpg", 0]],
     "question": "What colour is the shape on the left?", "expect": ["red"]},
    {"id": "small_text", "images": [["small_sign.jpg", 0]],
     "question": "What number is on the small sign?", "expect": ["24", "twenty-four", "twenty four"]},
    {"id": "count_six", "images": [["six_circles.jpg", 0]],
     "question": "How many circles are there?", "expect": ["6", "six"]},
    {"id": "partly_hidden", "images": [["hidden_star.jpg", 0]],
     "question": "What shape is partly hidden behind the grey box?", "expect": ["star"]},
    {"id": "cluttered", "images": [["cluttered_triangle.jpg", 0]],
     "question": "What is the big shape in the middle?", "expect": ["triangle"]},
    {"id": "dim_light", "images": [["dim_orange.jpg", 0]],
     "question": "What colour is the circle?", "expect": ["orange"]},
    {"id": "memory_show", "images": [["purple_square.jpg", 0]],
     "question": "What colour is this square?", "expect": ["purple", "violet"]},
    {"id": "memory_ask", "images": [["green_triangle.jpg", 0]],
     "question": "What colour was the square you just told me about?", "expect": ["purple", "violet"]},
]
INTERRUPT_TEXT = "Wait, stop. Actually, tell me something else."


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1 ships a scalable default font
    except TypeError:  # pragma: no cover - old Pillow
        for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default()


def background(seed: int = 1) -> Image.Image:
    """A desk-like scene: wooden gradient + a few static objects."""
    y = np.linspace(0, 1, H)[:, None]
    base = np.stack([150 - 40 * y + 0 * np.ones((H, W)), 120 - 35 * y + 0 * np.ones((H, W)), 95 - 30 * y + 0 * np.ones((H, W))], axis=-1)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 20, 120, 80), fill=(70, 70, 75))  # "monitor stand"
    d.rectangle((400, 300, 500, 370), fill=(200, 200, 190))  # "notepad"
    return img


def star(cx, cy, r_out, r_in, n=5):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = math.pi / 2 + i * math.pi / n
        pts.append((cx + r * math.cos(a), cy - r * math.sin(a)))
    return pts


def make_images() -> dict[str, Image.Image]:
    out = {}

    def canvas():
        img = background()
        return img, ImageDraw.Draw(img)

    img, d = canvas(); d.ellipse((171, 107, 341, 277), fill=(215, 30, 35)); out["red_circle.jpg"] = img
    img, d = canvas(); d.rectangle((176, 112, 336, 272), fill=(30, 70, 210)); out["blue_square.jpg"] = img
    img, d = canvas(); d.polygon([(256, 100), (170, 280), (342, 280)], fill=(30, 170, 60)); out["green_triangle.jpg"] = img
    img, d = canvas(); d.polygon(star(256, 192, 95, 40), fill=(240, 210, 20)); out["yellow_star.jpg"] = img
    img, d = canvas(); d.rectangle((166, 72, 346, 312), fill=(250, 250, 250)); d.text((256, 192), "7", fill=(10, 10, 10), font=_font(200), anchor="mm"); out["digit_7.jpg"] = img
    img, d = canvas(); d.rectangle((96, 132, 416, 252), fill=(250, 250, 250)); d.text((256, 192), "HELLO", fill=(10, 10, 10), font=_font(80), anchor="mm"); out["word_hello.jpg"] = img
    img, d = canvas()
    for cx in (150, 256, 362):
        d.ellipse((cx - 45, 147, cx + 45, 237), fill=(230, 120, 20))
    out["three_circles.jpg"] = img

    # ---- harder cases
    img, d = canvas(); d.ellipse((60, 130, 190, 260), fill=(215, 30, 35)); d.rectangle((322, 130, 452, 260), fill=(30, 70, 210))
    out["left_red_right_blue.jpg"] = img
    img, d = canvas(); d.rectangle((380, 30, 470, 70), fill=(250, 250, 250), outline=(30, 120, 40), width=3)
    d.text((425, 50), "EXIT 24", fill=(30, 120, 40), font=_font(20), anchor="mm"); out["small_sign.jpg"] = img
    img, d = canvas()
    for row, cy in enumerate((140, 250)):
        for cx in (150, 256, 362):
            d.ellipse((cx - 38, cy - 38, cx + 38, cy + 38), fill=(120, 60, 180))
    out["six_circles.jpg"] = img
    img, d = canvas(); d.polygon(star(230, 192, 110, 45), fill=(240, 210, 20)); d.rectangle((270, 70, 420, 320), fill=(128, 128, 128))
    out["hidden_star.jpg"] = img
    img, d = canvas()
    rng = np.random.default_rng(7)
    for _ in range(60):
        x, y = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 30))
        col = tuple(int(c) for c in rng.integers(40, 230, 3))
        d.rectangle((x, y, x + int(rng.integers(10, 40)), y + int(rng.integers(8, 30))), fill=col)
    d.polygon([(256, 95), (165, 285), (347, 285)], fill=(30, 170, 60), outline=(10, 60, 20), width=4)
    out["cluttered_triangle.jpg"] = img
    img, d = canvas(); d.ellipse((171, 107, 341, 277), fill=(235, 125, 20))
    out["dim_orange.jpg"] = Image.fromarray((np.asarray(img).astype(np.float32) * 0.3).astype(np.uint8))
    img, d = canvas(); d.rectangle((181, 117, 331, 267), fill=(130, 40, 170)); out["purple_square.jpg"] = img
    return out


def to_jpeg(img: Image.Image, quality: int = 75) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=quality)
    return b.getvalue()


def synthetic_speech(seconds: float, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Speech-like noise (syllable-rate amplitude modulation). Triggers the *energy* VAD only;
    Silero correctly ignores it. Used for offline/mock runs."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)
    x = rng.normal(0, 0.12, n) * env
    fade = np.minimum(1.0, np.minimum(t, seconds - t) * 20)
    return (x * fade).astype(np.float32)


def write_images() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, img in make_images().items():
        img.save(DATA / name, "JPEG", quality=85)
    (DATA / "cases.json").write_text(json.dumps({"cases": CASES, "hard_cases": HARD_CASES, "interrupt_text": INTERRUPT_TEXT}, indent=2))
