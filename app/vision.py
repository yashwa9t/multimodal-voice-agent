"""Phase 2: dynamic visual buffering.

The webcam produces ~30 frames/s. Sending all of them to a vision-language
model would be slow, expensive and pointless (consecutive frames are nearly
identical). Filtering happens in two stages:

1. **Browser (edge):** captures at a few fps, downscales to <=512 px and skips
   frames that are nearly identical to the last one sent (1 s heartbeat).
2. **Server (this module):** `KeyframeSelector` keeps a frame only when the
   scene has really changed compared to the last keyframe:
     change score = max(structure change, local change)
       structure = Hamming distance between 64-bit difference-hashes (dHash):
                   catches layout changes, ignores lighting;
       local     = share of cells in a 16x12 colour grid that changed a lot,
                   after normalising exposure: catches a *small* object
                   appearing (a global average would dilute it) while ignoring
                   lighting changes, sensor noise and small camera shake.
   Fast motion produces blurry frames, so a changed frame is kept as soon as
   the scene *settles* (small frame-to-frame change). During continuous motion
   one frame is kept every `vision_max_motion_interval_ms`, and once the motion
   ends the settled view is kept too.

Only the last few keyframes from around the current utterance are attached to
a model request, which keeps the context window small. They are re-encoded and
base64'd when they are kept, so the latency-critical path does no image work.
At request time, if the live view has changed since the last keyframe, it is
promoted to a keyframe on the spot so the model always sees the current scene.

Features are computed on a 1/8-scale JPEG decode (`Image.draft`), which costs
around a millisecond per frame.
"""
from __future__ import annotations

import base64
import collections
import io
import logging
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .bus import EventBus
from .config import Settings
from .events import StatusUpdate, VideoFrame, now_ms

log = logging.getLogger("vision")


# --------------------------------------------------------------- features
CELL_DIFF = 24.0  # mean abs RGB difference (0-255) for a grid cell to count as "changed"
LOCAL_GAIN = 8.0  # 12.5 % of cells changed -> score 1.0; 3 changed cells (~1.5 % of the view) -> ~0.12
HASH_MARGIN = 3.0  # dHash bits whose neighbouring pixels differ by less than this are "unsure"


@dataclass(slots=True)
class FrameFeatures:
    grad: np.ndarray  # 8x8 horizontal brightness differences (signs = dHash bits)
    thumb: np.ndarray  # 12x16x3 float32 RGB grid


def compute_features(img: Image.Image) -> FrameFeatures:
    px = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BOX), dtype=np.float32)
    grad = px[:, 1:] - px[:, :-1]
    thumb = np.asarray(img.convert("RGB").resize((16, 12), Image.Resampling.BOX), dtype=np.float32)
    return FrameFeatures(grad=grad, thumb=thumb)


def change_score(a: FrameFeatures, b: FrameFeatures) -> float:
    """0 = identical, 1 = completely different."""
    # Robust dHash distance: only count bits that are confident in *both* frames, so
    # sensor noise on flat surfaces (walls, desks) can't flip bits at random.
    sure = (np.abs(a.grad) > HASH_MARGIN) & (np.abs(b.grad) > HASH_MARGIN)
    structure = float((sure & (np.sign(a.grad) != np.sign(b.grad))).sum()) / 64.0
    gain = (a.thumb.reshape(-1, 3).mean(0) + 1.0) / (b.thumb.reshape(-1, 3).mean(0) + 1.0)
    cell = np.abs(a.thumb - b.thumb * gain).mean(axis=2)  # exposure-normalised per-cell difference
    local = float((cell > CELL_DIFF).mean()) * LOCAL_GAIN
    return min(1.0, max(structure, local))


def decode_small(jpeg: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(jpeg))
    img.draft("RGB", (64, 48))  # JPEG DCT-domain downscale: decodes 1/8 size, very fast
    return img.convert("RGB")


# ---------------------------------------------------------- selection logic
@dataclass(slots=True)
class Keyframe:
    seq: int
    t: float
    jpeg: bytes
    b64: str
    width: int
    height: int
    score: float
    reason: str
    gain: float = 1.0  # auto-exposure gain applied before sending (1.0 = untouched)


def auto_exposure_gain(img: Image.Image, dim_luma: float, target_luma: float, max_gain: float) -> float:
    """Gain that lifts a too-dark frame to a normal brightness, or 1.0 if the frame is bright enough."""
    luma = float(np.asarray(img.convert("L").resize((32, 24), Image.Resampling.BOX), dtype=np.float32).mean())
    if luma >= dim_luma:
        return 1.0
    return max(1.0, min(max_gain, target_luma / max(luma, 1.0)))


def apply_gain(img: Image.Image, gain: float) -> Image.Image:
    """Multiply R, G and B by the same factor: brighter, same hue (until a channel saturates)."""
    lut = [min(255, round(v * gain)) for v in range(256)]
    return img.convert("RGB").point(lut * 3)


@dataclass
class SelectorStats:
    received: int = 0
    kept: int = 0
    brightened: int = 0
    decode_ms_total: float = 0.0
    bytes_received: int = 0
    reasons: dict = field(default_factory=lambda: collections.Counter())

    def as_dict(self) -> dict:
        return {
            "frames_received": self.received,
            "keyframes_kept": self.kept,
            "reduction_pct": round(100.0 * (1 - self.kept / self.received), 1) if self.received else 0.0,
            "avg_feature_ms": round(self.decode_ms_total / self.received, 2) if self.received else 0.0,
            "kb_received": round(self.bytes_received / 1024, 1),
            "keyframes_brightened": self.brightened,
            "reasons": dict(self.reasons),
        }


class KeyframeSelector:
    """Pure decision logic (no I/O), reused by the offline evaluation script."""

    def __init__(self, change_threshold: float, stable_threshold: float, min_interval_ms: float, max_motion_interval_ms: float):
        self.change_threshold = change_threshold
        self.stable_threshold = stable_threshold
        self.min_interval_ms = min_interval_ms
        self.max_motion_interval_ms = max_motion_interval_ms
        self.last_kf_feat: FrameFeatures | None = None
        self.last_kf_t = -1e18
        self.prev_feat: FrameFeatures | None = None
        self.awaiting_settle = False  # a keyframe was taken mid-motion; keep the settled view too
        self.motion_start: float | None = None  # when the current unsettled change began

    def decide(self, feat: FrameFeatures, t: float) -> tuple[bool, str, float]:
        """Returns (keep?, reason, change score vs. last keyframe)."""
        if self.last_kf_feat is None:
            self._accept(feat, t)
            return True, "first", 1.0
        d_kf = change_score(feat, self.last_kf_feat)
        d_prev = change_score(feat, self.prev_feat) if self.prev_feat is not None else 0.0
        self.prev_feat = feat
        stable = d_prev <= self.stable_threshold
        if t - self.last_kf_t < self.min_interval_ms:
            return False, "", d_kf
        if d_kf >= self.change_threshold:
            if stable:
                self._accept(feat, t)
                return True, "scene-change", d_kf
            if self.motion_start is None:
                self.motion_start = t
            # Long, continuous motion: don't wait for it to settle forever.
            if t - self.motion_start >= self.max_motion_interval_ms and t - self.last_kf_t >= self.max_motion_interval_ms:
                self._accept(feat, t)
                self.awaiting_settle = True
                return True, "motion", d_kf
            return False, "", d_kf
        self.motion_start = None
        if self.awaiting_settle and stable:
            self.awaiting_settle = False
            if d_kf > self.stable_threshold:  # settled view differs from the mid-motion keyframe
                self._accept(feat, t)
                return True, "settled", d_kf
        return False, "", d_kf

    def force(self, feat: FrameFeatures, t: float) -> None:
        self._accept(feat, t)

    def _accept(self, feat: FrameFeatures, t: float) -> None:
        self.awaiting_settle = False
        self.motion_start = None
        self.last_kf_feat = feat
        self.last_kf_t = t
        self.prev_feat = feat


# ------------------------------------------------------------ bus component
class VisualBuffer:
    def __init__(self, bus: EventBus, s: Settings):
        self.bus = bus
        self.s = s
        self.selector = KeyframeSelector(
            s.vision_change_threshold, s.vision_stable_threshold, s.vision_min_interval_ms, s.vision_max_motion_interval_ms
        )
        self.keyframes: collections.deque[Keyframe] = collections.deque(maxlen=s.vision_buffer_size)
        self.stats = SelectorStats()
        self._latest: tuple[VideoFrame, FrameFeatures] | None = None
        self._last_status = 0.0
        self._frame_times: collections.deque[float] = collections.deque(maxlen=600)
        self.listeners: list = []  # called with every keyframe kept (e.g. SceneDescriber.on_keyframe)

    async def run(self) -> None:
        sub = self.bus.subscribe(VideoFrame)
        async for ev in sub:
            try:
                self.on_frame(ev)
            except Exception as e:  # a corrupt frame must never kill the session
                log.warning("bad video frame %s: %s", ev.seq, e)

    def on_frame(self, ev: VideoFrame) -> None:
        t0 = time.perf_counter()
        feat = compute_features(decode_small(ev.jpeg))
        self.stats.decode_ms_total += (time.perf_counter() - t0) * 1000
        self.stats.received += 1
        self.stats.bytes_received += len(ev.jpeg)
        self._frame_times.append(ev.t)
        self._latest = (ev, feat)
        keep, reason, score = self.selector.decide(feat, ev.t)
        if keep:
            self._keep(ev, reason, score)
        now = now_ms()
        if keep or now - self._last_status > 1000:
            self._last_status = now
            self.bus.publish(StatusUpdate(data={"type": "vision", **self.stats.as_dict()}))

    def _keep(self, ev: VideoFrame, reason: str, score: float) -> None:
        img = Image.open(io.BytesIO(ev.jpeg))
        w, h = img.size
        jpeg = ev.jpeg
        changed = False
        max_side = self.s.vision_send_max_side
        if max(w, h) > max_side:  # browser normally already sends <=512 px
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            changed = True
        gain = 1.0
        if self.s.vision_auto_exposure:
            gain = auto_exposure_gain(img, self.s.vision_dim_luma, self.s.vision_target_luma, self.s.vision_max_gain)
            if gain > 1.0:
                img = apply_gain(img, gain)
                changed = True
                self.stats.brightened += 1
        if changed:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=self.s.vision_jpeg_quality)
            jpeg = buf.getvalue()
            w, h = img.size
        self.keyframes.append(
            Keyframe(ev.seq, ev.t, jpeg, base64.b64encode(jpeg).decode("ascii"), w, h, round(score, 3), reason, round(gain, 2))
        )
        self.stats.kept += 1
        self.stats.reasons[reason] += 1
        for listener in self.listeners:
            try:
                listener(self.keyframes[-1])
            except Exception as e:
                log.warning("keyframe listener failed: %s", e)

    def select_for_turn(self, utterance_start_t: float | None) -> tuple[list[Keyframe], dict]:
        """Keyframes to attach to a model request, plus accounting for the report."""
        # Make sure the model sees the *current* view even if the scene is mid-change.
        if self._latest is not None and self.selector.last_kf_feat is not None:
            ev, feat = self._latest
            score = change_score(feat, self.selector.last_kf_feat)
            if score >= self.s.vision_change_threshold and (not self.keyframes or self.keyframes[-1].seq != ev.seq):
                self.selector.force(feat, ev.t)
                self._keep(ev, "turn-refresh", score)
        if not self.keyframes:
            return [], {"frames_sent": 0, "frames_in_window": 0}
        now = now_ms()
        start = (utterance_start_t if utterance_start_t is not None else now) - self.s.vision_lookback_ms
        frames = [kf for kf in self.keyframes if kf.t >= start] or [self.keyframes[-1]]
        frames = frames[-self.s.vision_max_frames_per_turn :]
        in_window = sum(1 for t in self._frame_times if t >= start)
        per_img = self.s.vision_tokens_per_image
        info = {
            "frames_sent": len(frames),
            "frames_in_window": in_window,  # what a naive "send every frame" pipeline would send
            "image_tokens_sent": len(frames) * per_img,
            "image_tokens_naive": in_window * per_img,
            "newest_frame_age_ms": round(now - frames[-1].t, 1),
            "exposure_gain": max(kf.gain for kf in frames),
        }
        return frames, info
