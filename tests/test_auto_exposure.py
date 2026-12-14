"""Auto-exposure: a too-dark keyframe is brightened (same hue) before any model sees it;
normal frames are sent untouched."""
import asyncio
import io

import numpy as np
from PIL import Image

from app.bus import EventBus
from app.config import Settings
from app.events import VideoFrame, now_ms
from app.vision import VisualBuffer, apply_gain, auto_exposure_gain
from bench.assets import make_images, to_jpeg


def _mean_rgb(jpeg: bytes, box) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB").crop(box)
    return np.asarray(img, dtype=np.float32).reshape(-1, 3).mean(0)


def _keyframe(name: str, **kw):
    async def main():
        vb = VisualBuffer(EventBus(), Settings(_env_file=None, **kw))
        vb.on_frame(VideoFrame(seq=1, t=now_ms(), jpeg=to_jpeg(make_images()[name])))
        return vb

    return asyncio.run(main())


def test_dim_frame_is_brightened_and_keeps_its_hue():
    vb = _keyframe("dim_orange.jpg")
    kf = vb.keyframes[-1]
    assert kf.gain > 2.5 and vb.stats.brightened == 1
    w, h = kf.width, kf.height
    r, g, b = _mean_rgb(kf.jpeg, (w // 2 - 10, h // 2 - 10, w // 2 + 10, h // 2 + 10))  # centre of the circle
    assert r > 180 and 100 < g < 200 and b < 60  # orange again, not brown
    _frames, info = vb.select_for_turn(None)
    assert info["exposure_gain"] == kf.gain  # visible in the per-turn trace


def test_normal_frames_are_untouched():
    for name in ("red_circle.jpg", "digit_7.jpg", "six_circles.jpg", "small_sign.jpg"):
        vb = _keyframe(name)
        kf = vb.keyframes[-1]
        assert kf.gain == 1.0 and vb.stats.brightened == 0, name


def test_can_be_switched_off():
    vb = _keyframe("dim_orange.jpg", vision_auto_exposure=False)
    assert vb.keyframes[-1].gain == 1.0


def test_gain_is_capped_and_uniform():
    black = Image.new("RGB", (64, 48), (2, 1, 0))
    assert auto_exposure_gain(black, 60, 110, 4.0) == 4.0  # never amplify noise without limit
    px = apply_gain(Image.new("RGB", (4, 4), (60, 40, 10)), 2.0).getpixel((0, 0))
    assert px == (120, 80, 20)  # same factor on every channel: hue preserved
