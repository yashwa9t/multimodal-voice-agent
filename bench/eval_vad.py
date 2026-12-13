"""Phase 1 evaluation: how precise is voice activity detection (VAD)?

    pip install espeakng-loader          # offline speech synthesizer, used to build test speech
    python -m bench.eval_vad             # Silero vs. energy VAD, clean and noisy
    python -m bench.eval_vad --wav me1.wav me2.wav   # use your own recorded sentences instead

We build a ~2-minute track with exact ground truth: spoken questions (some with a
short "thinking" pause inside), silent gaps, and distractors that are NOT speech
(keyboard clicks, a knock, a noise burst, a musical chord), then mix in background
noise at several signal-to-noise ratios. The track goes through the SAME
VADProcessor state machine the server uses, 32 ms frame by 32 ms frame.

Reported:
  frame precision / recall / F1   raw model decision (p >= threshold) vs. true speech frames
  turns found / missed            a SpeechStarted inside each spoken question
  false starts                    SpeechStarted while only a distractor was playing
  cut-offs                        SpeechStopped inside a question's internal 200 ms pause
  onset delay                     true speech start -> SpeechStarted
  pause / end delay               true speech end -> SpeechPaused (speculative start) / SpeechStopped
  false barge-ins / min           SpeechStarted on the distractor-only track while the bot "speaks"
"""
from __future__ import annotations

import argparse
import ctypes
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.audio import float32_to_pcm16, read_wav_mono16, resample
from app.config import Settings
from app.events import AudioFrame, SpeechPaused, SpeechStarted, SpeechStopped
from app.vad import FRAME_MS, FRAME_SAMPLES, EnergyVAD, SileroVAD, VADProcessor, find_silero_model

SR = 16000
RESULTS = Path(__file__).resolve().parent / "results"

QUESTIONS = [
    "What colour is the mug I am holding?",
    "Can you read the word on this card?",
    "How many circles do you see, roughly?",
    "What shape is this, and what colour is it?",
    "Is the light in the room on or off?",
    "Tell me what is behind me.",
    "Which number am I showing you now?",
    "Describe the object in my hand, please.",
]
SPLIT_AT = {1, 3, 6}  # these questions get a 200 ms "thinking" pause in the middle


# ----------------------------------------------------------------- speech sources
def espeak_clips(texts: list[str]) -> list[np.ndarray]:
    import espeakng_loader  # pip install espeakng-loader

    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    cb_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
    buf: list[np.ndarray] = []

    @cb_type
    def cb(wav, n, _events):
        if n > 0:
            buf.append(np.ctypeslib.as_array(wav, shape=(n,)).copy())
        return 0

    rate = lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0)  # 2 = synchronous
    lib.espeak_SetSynthCallback(cb)
    lib.espeak_SetVoiceByName(b"en-us")
    lib.espeak_SetParameter(1, 160, 0)  # words per minute
    out = []
    for text in texts:
        buf.clear()
        t = text.encode()
        lib.espeak_Synth(t, len(t) + 1, 0, 0, 0, 0x1, None, None)
        lib.espeak_Synchronize()
        out.append(resample(np.concatenate(buf).astype(np.float32) / 32768, rate, SR))
    return out


def wav_clips(paths: list[str]) -> list[np.ndarray]:
    clips = []
    for p in paths:
        x, sr = read_wav_mono16(p)
        clips.append(resample(x, sr, SR) if sr != SR else x)
    return clips


def trim(x: np.ndarray, rel_db: float = -35.0) -> np.ndarray:
    """Cut leading/trailing silence so the ground truth starts at the first sound."""
    frames = len(x) // 160
    rms = np.sqrt(np.mean(x[: frames * 160].reshape(frames, 160) ** 2, axis=1) + 1e-12)
    on = np.where(20 * np.log10(rms / rms.max()) > rel_db)[0]
    return x[on[0] * 160 : (on[-1] + 1) * 160] if len(on) else x


def split_in_two(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a clip at its quietest 30 ms near the middle (a natural word gap)."""
    w = 480
    mid = len(x) // 2
    lo, hi = int(len(x) * 0.3), int(len(x) * 0.7)
    energies = [(np.sum(x[i : i + w] ** 2), i) for i in range(lo, hi - w, 80)]
    cut = min(energies)[1] + w // 2 if energies else mid
    return x[:cut], x[cut:]


# ----------------------------------------------------------------- distractors
def distractors(rng: np.random.Generator) -> dict[str, np.ndarray]:
    t = np.arange(int(0.8 * SR)) / SR
    clicks = np.zeros(int(1.2 * SR), np.float32)
    for k in range(9):  # keyboard: short decaying clicks
        i = int((0.05 + 0.12 * k + rng.uniform(0, 0.03)) * SR)
        n = 160
        clicks[i : i + n] += (rng.standard_normal(n) * np.exp(-np.arange(n) / 25) * 0.5).astype(np.float32)
    knock = np.zeros(int(0.8 * SR), np.float32)
    for k in range(3):  # door knock: low thumps
        i = int(0.2 * k * SR)
        tt = np.arange(1600) / SR
        knock[i : i + 1600] += (np.sin(2 * np.pi * 90 * tt) * np.exp(-tt * 40) * 0.6).astype(np.float32)
    burst = (rng.standard_normal(int(0.5 * SR)) * 0.15).astype(np.float32)  # e.g. a bag rustle / air
    chord = sum(np.sin(2 * np.pi * f * t) for f in (262, 330, 392)) * 0.08 * np.minimum(1, t * 20)  # music
    return {"keyboard": clicks, "knock": knock, "noise burst": burst, "music chord": chord.astype(np.float32)}


def background(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink-ish room noise (fan / traffic): white noise through a gentle low-pass."""
    w = rng.standard_normal(n + 64).astype(np.float32)
    y = np.convolve(w, np.ones(64) / 8, mode="valid")[:n]
    return y / (np.sqrt(np.mean(y**2)) + 1e-9)


# ----------------------------------------------------------------- the test track
@dataclass
class Track:
    audio: np.ndarray
    speech: np.ndarray  # per-sample truth: 1 inside a spoken segment (word gaps excluded)
    questions: list[tuple[int, int, list[tuple[int, int]]]] = field(default_factory=list)  # start, end, inner pauses
    distractor_spans: list[tuple[int, int, str]] = field(default_factory=list)


def build_track(clips: list[np.ndarray], seed: int = 1) -> Track:
    rng = np.random.default_rng(seed)
    dis = list(distractors(rng).items())
    parts: list[np.ndarray] = []
    truth: list[np.ndarray] = []
    tr = Track(np.zeros(0), np.zeros(0))
    pos = 0

    def add(x: np.ndarray, is_speech: bool) -> None:
        nonlocal pos
        parts.append(x.astype(np.float32))
        if is_speech:  # frame truth: loud parts of the clip only (ignores gaps between words)
            frames = -(-len(x) // 160)
            pad = np.pad(x, (0, frames * 160 - len(x)))
            rms = np.sqrt(np.mean(pad.reshape(frames, 160) ** 2, axis=1) + 1e-12)
            loud = 20 * np.log10(rms / (rms.max() + 1e-12)) > -30
            truth.append(np.repeat(loud, 160)[: len(x)].astype(np.int8))
        else:
            truth.append(np.zeros(len(x), np.int8))
        pos += len(x)

    add(np.zeros(SR, np.float32), False)
    for i, clip in enumerate(clips):
        clip = trim(clip) * (0.5 / (np.abs(clip).max() + 1e-9))
        start = pos
        pauses = []
        if i in SPLIT_AT:
            a, b = split_in_two(clip)
            add(a, True)
            pauses.append((pos, pos + int(0.2 * SR)))
            add(np.zeros(int(0.2 * SR), np.float32), False)
            add(b, True)
        else:
            add(clip, True)
        tr.questions.append((start, pos, pauses))
        add(np.zeros(int(rng.uniform(0.9, 1.4) * SR), np.float32), False)
        name, d = dis[i % len(dis)]
        tr.distractor_spans.append((pos, pos + len(d), name))
        add(d, False)
        add(np.zeros(int(rng.uniform(0.9, 1.4) * SR), np.float32), False)
    tr.audio = np.concatenate(parts)
    tr.speech = np.concatenate(truth)
    return tr


def distractor_only_track(seed: int = 2, minutes: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dis = list(distractors(rng).values())
    parts = []
    while sum(len(p) for p in parts) < minutes * 60 * SR:
        parts += [dis[len(parts) % len(dis)], np.zeros(int(rng.uniform(0.5, 1.5) * SR), np.float32)]
    return np.concatenate(parts)


def add_noise(x: np.ndarray, speech: np.ndarray, snr_db: float | None, seed: int = 3) -> np.ndarray:
    if snr_db is None:
        return x
    sp = x[speech > 0]
    level = np.sqrt(np.mean(sp**2)) / (10 ** (snr_db / 20))
    return x + background(len(x), np.random.default_rng(seed)) * level


# ----------------------------------------------------------------- running the real state machine
class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[int, object]] = []
        self.frame = 0

    def publish(self, ev: object) -> None:
        self.events.append((self.frame, ev))


def run_vad(model, x: np.ndarray, s: Settings, bot_speaking: bool = False):
    rec = Recorder()
    proc = VADProcessor(rec, model, s)  # type: ignore[arg-type]
    proc.bot_speaking = bot_speaking
    model.reset()
    probs = []
    n = len(x) // FRAME_SAMPLES
    for k in range(n):
        rec.frame = k
        frame = x[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES]
        proc.process(AudioFrame(seq=k, pcm=float32_to_pcm16(np.clip(frame, -1, 1)), t=k * FRAME_MS / 1000))
        probs.append(proc.last_prob)
    return np.array(probs), rec.events


def score(tr: Track, x: np.ndarray, model, s: Settings) -> dict:
    probs, events = run_vad(model, x, s)
    n = len(probs)
    truth = np.array([tr.speech[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].mean() > 0.5 for k in range(n)])
    pred = probs >= s.vad_threshold
    tp, fp, fn = int(np.sum(pred & truth)), int(np.sum(pred & ~truth)), int(np.sum(~pred & truth))
    prec, rec_ = tp / max(1, tp + fp), tp / max(1, tp + fn)
    fms = FRAME_MS
    to_ms = lambda frame: frame * fms  # noqa: E731
    starts = [f for f, e in events if isinstance(e, SpeechStarted)]
    stops = [f for f, e in events if isinstance(e, SpeechStopped)]
    pauses = [f for f, e in events if isinstance(e, SpeechPaused)]
    found = missed = cut = 0
    onset, pause_d, end_d = [], [], []
    for q0, q1, inner in tr.questions:
        f0, f1 = q0 / FRAME_SAMPLES, q1 / FRAME_SAMPLES
        st = [f for f in starts if f0 - 2 <= f <= f1]
        if not st:
            missed += 1
            continue
        found += 1
        onset.append(to_ms(st[0] + 1) - q0 / SR * 1000)
        for p0, p1 in inner:
            if any(p0 / FRAME_SAMPLES <= f <= p1 / FRAME_SAMPLES + 2 for f in stops):
                cut += 1
        after_p = [f for f in pauses if f >= f1 - 1]
        after_s = [f for f in stops if f >= f1 - 1]
        if after_p:
            pause_d.append(to_ms(after_p[0] + 1) - q1 / SR * 1000)
        if after_s:
            end_d.append(to_ms(after_s[0] + 1) - q1 / SR * 1000)
    false_starts = sum(
        1 for f in starts for d0, d1, _ in tr.distractor_spans if d0 / FRAME_SAMPLES <= f <= d1 / FRAME_SAMPLES + 4
    )
    med = lambda v: round(float(np.median(v))) if v else None  # noqa: E731
    return {
        "precision": round(prec, 3), "recall": round(rec_, 3), "f1": round(2 * prec * rec_ / max(1e-9, prec + rec_), 3),
        "turns_found": f"{found}/{len(tr.questions)}", "false_starts": false_starts, "cut_offs": cut,
        "onset_ms": med(onset), "pause_ms": med(pause_d), "end_ms": med(end_d),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", nargs="*", help="your own recorded sentences (one question per file)")
    args = ap.parse_args()
    s = Settings(_env_file=None)
    if args.wav:
        clips, source = wav_clips(args.wav), f"{len(args.wav)} recorded files"
    else:
        try:
            clips, source = espeak_clips(QUESTIONS), "espeak-ng synthetic voice (8 questions)"
        except ImportError:
            raise SystemExit("Install the offline speech synthesizer first:  pip install espeakng-loader\n"
                             "or pass your own recordings:  python -m bench.eval_vad --wav q1.wav q2.wav ...")
    tr = build_track(clips)
    silero_path = find_silero_model(s.silero_model_path)
    models = {"silero": SileroVAD(silero_path)} if silero_path else {}
    models["energy (baseline)"] = EnergyVAD(s.energy_vad_threshold_db)
    rows = []
    for name, model in models.items():
        for snr in (None, 20, 10, 5):
            x = add_noise(tr.audio, tr.speech, snr)
            r = score(tr, x, model, s)
            rows.append({"vad": name, "noise": "clean" if snr is None else f"{snr} dB SNR", **r})
            print(rows[-1])
    barge = []
    dx = distractor_only_track()
    for name, model in models.items():
        _, ev = run_vad(model, dx, s, bot_speaking=True)
        n = sum(1 for _, e in ev if isinstance(e, SpeechStarted))
        barge.append((name, round(n / (len(dx) / SR / 60), 1)))

    cols = ["vad", "noise", "precision", "recall", "f1", "turns_found", "false_starts", "cut_offs", "onset_ms", "pause_ms", "end_ms"]
    md = ["# Voice activity detection evaluation (Phase 1)", "",
          f"Speech: {source}; track {len(tr.audio) / SR:.0f} s with {len(tr.questions)} questions "
          f"({len(SPLIT_AT)} with a 200 ms pause inside) and {len(tr.distractor_spans)} non-speech distractors "
          "(keyboard, knock, noise burst, music chord). Same `VADProcessor` as the server, 32 ms frames, "
          f"settings: start {s.vad_threshold}, stop {s.vad_neg_threshold}, min speech {s.vad_min_speech_ms} ms, "
          f"pause {s.vad_eager_pause_ms} ms, end {s.vad_end_silence_ms} ms.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    md += ["", "False barge-ins while the bot is speaking (distractor-only track, stricter barge-in settings: "
           f"threshold {s.barge_in_threshold}, min {s.barge_in_min_speech_ms} ms):", ""]
    md += [f"* {name}: {v} per minute" for name, v in barge]
    md += ["", "precision/recall/F1 = per 32 ms frame, model decision vs. true speech frames; turns_found = questions that "
           "triggered SpeechStarted; false_starts = SpeechStarted during a distractor; cut_offs = turn ended inside a "
           "question's internal 200 ms pause; onset/pause/end = median ms from true speech start/end to SpeechStarted / "
           "SpeechPaused (speculative start) / SpeechStopped (turn committed).",
           "", "Known weakness: sustained musical tones can look like voiced speech to Silero (see false_starts). "
           "Two later layers stop that from becoming a reply: speech-to-text returns no words for music, and the "
           "orchestrator ignores turns with an empty transcript; while the bot talks, the stricter barge-in settings apply."]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "vad_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RESULTS / "vad_eval.json").write_text(json.dumps({"rows": rows, "false_barge_ins_per_min": barge}, indent=1))
    print("\n".join(md))
    print(f"\nsaved {RESULTS / 'vad_eval.md'}")


if __name__ == "__main__":
    main()
