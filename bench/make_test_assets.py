"""Generate benchmark inputs.

    python -m bench.make_test_assets                 # images + spoken questions via your TTS provider
    python -m bench.make_test_assets --tts synthetic # images + speech-like noise (offline/mock runs)

Images have known content (colour, shape, digit, word, count, a scene change),
so answers can be scored automatically. The spoken questions are synthesized
once with the configured TTS (Deepgram/OpenAI) and saved as 16 kHz WAV files,
which makes every benchmark run use identical audio.
"""
from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np

from app.audio import encode_wav, float32_to_pcm16, pcm16_to_float32, resample
from app.config import get_settings
from bench.assets import CASES, DATA, HARD_CASES, INTERRUPT_TEXT, synthetic_speech, write_images

AUDIO_DIR = DATA / "audio"


async def synthesize(engine, text: str) -> np.ndarray:
    async def one():
        yield text

    pcm = b"".join([c async for c in engine.synthesize(one())])
    return resample(pcm16_to_float32(pcm), engine.sample_rate, 16000)


def save(name: str, x: np.ndarray) -> None:
    lead = np.zeros(int(0.3 * 16000), dtype=np.float32)  # 300 ms of silence before speaking
    (AUDIO_DIR / name).write_bytes(encode_wav(float32_to_pcm16(np.concatenate([lead, x])), 16000))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default=None, help="deepgram | openai | synthetic (default: TTS_PROVIDER from .env)")
    args = ap.parse_args()

    write_images()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    mode = args.tts or s.tts_provider
    texts = {c["id"]: c["question"] for c in CASES + HARD_CASES} | {"interrupt": INTERRUPT_TEXT}

    if mode in ("synthetic", "mock"):
        for i, (cid, text) in enumerate(texts.items()):
            save(f"{cid}.wav", synthetic_speech(1.0 + 0.04 * len(text.split()), seed=i))
    else:
        from app.tts import make_tts

        engine = make_tts(s.model_copy(update={"tts_provider": mode}))
        try:
            for cid, text in texts.items():
                save(f"{cid}.wav", await synthesize(engine, text))
                print(f"  synthesized {cid}: {text!r}")
        finally:
            await engine.close()
    (AUDIO_DIR / "source.json").write_text(json.dumps({"mode": mode}))
    print(f"wrote images to {DATA} and audio ({mode}) to {AUDIO_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
