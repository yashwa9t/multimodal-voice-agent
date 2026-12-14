"""Phase 2 evaluation: compute saved vs. visual information retained.

    python -m bench.eval_frame_filter                 # synthetic 90 s webcam scenario
    python -m bench.eval_frame_filter --video my.mp4  # your own recording (needs opencv-python)

The synthetic scenario has ground truth: a desk where objects appear, get
swapped and removed (semantic changes) plus distractors that should NOT
produce new keyframes (sensor noise, camera shake, a lighting change, a
person walking through). Each frame goes through the same JPEG +
feature-extraction path as the live server, then through each policy:

  * adaptive  - our KeyframeSelector at several change thresholds
  * uniform   - keep one frame every N seconds (the obvious baseline)
  * all       - keep every frame (5 fps)

and we report:
  kept/min            how many images would reach the model (cost)
  recall              share of semantic scene changes captured at all
  delay               how long after a change settles until it is captured
  freshness           share of time the newest keyframe shows the current scene
  redundant           keyframes that add no new semantic content
"""
from __future__ import annotations

import argparse
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.vision import KeyframeSelector, compute_features, decode_small
from bench.assets import _font, background

RESULTS = Path(__file__).resolve().parent / "results"
FPS = 5
DURATION = 90.0
W, H = 512, 384


@dataclass
class Frame:
    t: float  # seconds
    scene: int  # semantic scene id; -1 while an object is moving in/out
    jpeg: bytes
    feat: object = None


# --------------------------------------------------------- synthetic webcam
def draw_object(d: ImageDraw.ImageDraw, o: dict, dx: float = 0) -> None:
    x, y = o["pos"][0] + dx, o["pos"][1]
    s = o["size"]
    if o["shape"] == "circle":
        d.ellipse((x - s, y - s, x + s, y + s), fill=o["color"])
    elif o["shape"] == "rect":
        d.rectangle((x - s, y - s * 0.7, x + s, y + s * 0.7), fill=o["color"])
    elif o["shape"] == "tri":
        d.polygon([(x, y - s), (x - s, y + s), (x + s, y + s)], fill=o["color"])
    elif o["shape"] == "note":
        d.rectangle((x - s, y - s * 0.7, x + s, y + s * 0.7), fill=(245, 245, 240))
        d.text((x, y), o["text"], fill=(15, 15, 15), font=_font(int(s)), anchor="mm")


MUG = {"shape": "circle", "color": (200, 40, 40), "pos": (300, 210), "size": 55}
BOOK = {"shape": "rect", "color": (40, 70, 200), "pos": (250, 200), "size": 85}
TRI = {"shape": "tri", "color": (40, 170, 60), "pos": (410, 150), "size": 45}
NOTE = {"shape": "note", "text": "42", "pos": (256, 190), "size": 90}

# (start s, duration s, kind, payload)
EVENTS = [
    (8.0, 1.0, "enter", ("mug", MUG)),
    (20.0, 1.2, "swap", ("mug", "book", BOOK)),
    (32.0, 2.0, "shake", 5),  # distractor
    (40.0, 3.0, "light", 0.82),  # distractor (persists)
    (50.0, 1.0, "enter", ("tri", TRI)),
    (60.0, 2.5, "pass", None),  # distractor: someone walks through the frame
    (70.0, 1.0, "exit", "book"),
    (80.0, 1.0, "enter", ("note", NOTE)),
]


def synth_frames(seed: int = 0) -> list[Frame]:
    rng = np.random.default_rng(seed)
    bg = background()
    objects: dict[str, dict] = {}
    scene = 0
    light = 1.0
    applied: set[int] = set()  # semantic events are applied exactly once, when they complete
    frames = []
    for i in range(int(DURATION * FPS)):
        t = i / FPS
        moving: tuple[str, dict, float] | None = None
        shake = 0
        person_x = None
        transition = False
        for k, (start, dur, kind, payload) in enumerate(EVENTS):
            if t < start:
                continue
            p = min(1.0, (t - start) / dur)
            done = t >= start + dur
            if done and kind in ("enter", "swap", "exit"):
                if k in applied:
                    continue
                applied.add(k)
            if kind == "enter":
                name, obj = payload
                if done:
                    objects[name] = obj
                    scene += 1
                else:
                    moving, transition = (name, obj, (1 - p) * 320), True
            elif kind == "swap":
                old, new, obj = payload
                if done:
                    objects.pop(old, None)
                    objects[new] = obj
                    scene += 1
                else:
                    transition = True
                    if p < 0.5:
                        moving = (old, objects.get(old, obj), p * 2 * 320)
                    else:
                        objects.pop(old, None)
                        moving = (new, obj, (1 - (p - 0.5) * 2) * 320)
            elif kind == "exit":
                name = payload
                if done:
                    objects.pop(name, None)
                    scene += 1
                elif name in objects:
                    moving, transition = (name, objects[name], p * 320), True
            elif kind == "shake" and not done:
                shake = payload
            elif kind == "light":
                light = 1.0 - (1.0 - payload) * p
            elif kind == "pass" and not done:
                person_x = -150 + p * (W + 300)
                transition = True
        img = bg.copy()
        d = ImageDraw.Draw(img)
        for name, o in objects.items():
            if moving and moving[0] == name:
                continue
            draw_object(d, o)
        if moving:
            draw_object(d, moving[1], dx=moving[2])
        if person_x is not None:
            d.ellipse((person_x - 110, 40, person_x + 110, H + 120), fill=(185, 140, 115))
        a = np.asarray(img, dtype=np.float32)
        if shake:
            a = np.roll(a, (int(rng.integers(-shake, shake + 1)), int(rng.integers(-shake, shake + 1))), axis=(0, 1))
        a = a * light + rng.normal(0, 3.0, a.shape)  # exposure + sensor noise
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=75)
        frames.append(Frame(t, -1 if transition else scene, buf.getvalue()))
    return frames


def video_frames(path: str) -> list[Frame]:
    import cv2  # optional dependency

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / FPS))
    out, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = Image.fromarray(bgr[:, :, ::-1])
            img.thumbnail((W, W))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=75)
            out.append(Frame(i / fps, 0, buf.getvalue()))
        i += 1
    return out


# ----------------------------------------------------------------- policies
def adaptive(frames: list[Frame], thr: float) -> list[int]:
    sel = KeyframeSelector(thr, 0.06, 250, 1000)
    return [i for i, f in enumerate(frames) if sel.decide(f.feat, f.t * 1000)[0]]


def uniform(frames: list[Frame], period: float) -> list[int]:
    kept, last = [], -1e9
    for i, f in enumerate(frames):
        if f.t - last >= period - 1e-9:
            kept.append(i)
            last = f.t
    return kept


def score(frames: list[Frame], kept: list[int]) -> dict:
    dur_min = (frames[-1].t - frames[0].t + 1 / FPS) / 60
    res = {"kept": len(kept), "kept_per_min": round(len(kept) / dur_min, 1)}
    scenes = sorted({f.scene for f in frames if f.scene >= 0})
    if len(scenes) <= 1:  # real video: no ground truth
        return res
    kept_set = set(kept)
    delays, captured_1s = [], 0
    for s in scenes:
        settle = next(f.t for f in frames if f.scene == s)
        hits = [frames[i].t for i in kept if frames[i].scene == s]
        if hits:
            delays.append(hits[0] - settle)
            captured_1s += hits[0] - settle <= 1.0
    fresh = n = 0
    latest_scene = None
    redundant = 0
    prev_kept_scene = None
    for i, f in enumerate(frames):
        if i in kept_set:
            if f.scene >= 0 and f.scene == prev_kept_scene:
                redundant += 1
            if f.scene >= 0:
                prev_kept_scene = f.scene
            latest_scene = f.scene if f.scene >= 0 else latest_scene
        if f.scene >= 0:
            n += 1
            fresh += latest_scene == f.scene
    res.update(
        recall=f"{len(delays)}/{len(scenes)}",
        recall_1s=f"{captured_1s}/{len(scenes)}",
        mean_delay_s=round(float(np.mean(delays)), 2) if delays else None,
        max_delay_s=round(float(np.max(delays)), 2) if delays else None,
        freshness_pct=round(100 * fresh / n, 1),
        redundant=redundant,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="evaluate on a recorded video instead of the synthetic scenario")
    args = ap.parse_args()
    frames = video_frames(args.video) if args.video else synth_frames()
    t0 = time.perf_counter()
    for f in frames:
        f.feat = compute_features(decode_small(f.jpeg))
    feat_ms = (time.perf_counter() - t0) * 1000 / len(frames)

    policies: list[tuple[str, list[int]]] = [("all frames (5 fps)", list(range(len(frames))))]
    for p in (1.0, 2.0, 5.0):
        policies.append((f"uniform every {p:g}s", uniform(frames, p)))
    for thr in (0.08, 0.12, 0.15, 0.2, 0.3):
        policies.append((f"adaptive thr={thr}", adaptive(frames, thr)))
    rows = [(name, score(frames, kept)) for name, kept in policies]

    cols = ["kept", "kept_per_min", "recall", "recall_1s", "mean_delay_s", "max_delay_s", "freshness_pct", "redundant"]
    cols = [c for c in cols if any(c in r for _, r in rows)]
    n_sem = len({f.scene for f in frames if f.scene >= 0}) - 1
    src = args.video or f"synthetic {DURATION:.0f}s scenario, {FPS} fps, {len(frames)} frames, {n_sem} semantic changes + 3 distractors (shake, lighting, person walking by)"
    lines = [
        "# Frame filter evaluation (Phase 2)",
        "",
        f"Source: {src}. Feature extraction: **{feat_ms:.2f} ms/frame** (1/8-scale JPEG decode + dHash + colour thumbnail).",
        "",
        "| policy | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, r in rows:
        lines.append(f"| {name} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines += [
        "",
        "recall = semantic scene changes captured at all; recall_1s = captured within 1 s of settling; "
        "freshness = % of time the newest keyframe shows the current scene; redundant = keyframes with no new semantic content "
        "(caused by distractors). Per turn the model receives at most 2 keyframes (VISION_MAX_FRAMES_PER_TURN) instead of every frame in the "
        "utterance window (~20 frames for a 4 s question at 5 fps).",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / ("frame_filter.md" if not args.video else f"frame_filter_{Path(args.video).stem}.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pts = [(n, r) for n, r in rows if "mean_delay_s" in r and r["mean_delay_s"] is not None]
        if pts:
            groups: dict[tuple, list[str]] = {}  # merge policies that landed on the same point
            for n, r in pts:
                groups.setdefault((r["kept_per_min"], r["mean_delay_s"], r["freshness_pct"]), []).append(n)
            fig, ax = plt.subplots(figsize=(7, 4.2))
            for (x, y, fresh), names in groups.items():
                is_adaptive = names[0].startswith("adaptive")
                label = ("adaptive thr=" + "/".join(n.split("=")[1] for n in names)) if is_adaptive else ", ".join(names)
                ax.scatter(x, y, s=20 + 2 * fresh, color="#3fb6a8" if is_adaptive else "#8b949e")
                ax.annotate(f"{label} ({fresh:.0f}% fresh)", (x, y), fontsize=7, xytext=(5, 5), textcoords="offset points")
            ax.set_xscale("log")
            ax.set_xlabel("images kept per minute (cost, log scale)")
            ax.set_ylabel("mean delay to capture a scene change (s)")
            ax.set_title("Compute saved vs. visual information retained\n(bubble size = freshness)")
            fig.tight_layout()
            fig.savefig(out.with_suffix(".png"), dpi=120)
            print(f"saved {out} and {out.with_suffix('.png')}")
    except Exception as e:
        print("chart skipped:", e)


if __name__ == "__main__":
    main()
