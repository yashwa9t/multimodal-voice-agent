"""Two diagnostics for the real providers (needs .env with both keys):

    python -m scripts.diagnose            # both
    python -m scripts.diagnose --flux     # only the Flux probe
    python -m scripts.diagnose --idle     # only the idle-connection test

1. Idle test: does a connection get slower after sitting unused for a few seconds?
   In a conversation there are seconds of silence between requests; if the server
   closes idle connections, every turn pays for a brand-new one (two extra round trips).
2. Flux probe: streams one recorded test question to Deepgram Flux with the app's exact
   settings and prints every message that comes back, so we can see why no turn ends.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

from app.audio import float32_to_pcm16, read_wav_mono16, resample
from app.config import get_settings
from app.flux import FluxTurnProcessor
from app.llm import make_llm
from scripts.check_providers import image_messages, try_llm

GAPS = [0, 3, 8, 15, 30]


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


async def idle_test(s) -> None:
    print("Idle test: first-byte time after the connection sat unused for N seconds")
    print(f"{'idle s':>7} {'TTS first audio':>16} {'Gemini first word':>18}")
    url = f"https://{s.deepgram_host}/v1/speak?model={s.deepgram_tts_model}&encoding=linear16&sample_rate=24000&container={s.deepgram_tts_container}"
    llm = make_llm(s)
    msgs = image_messages()
    async with httpx.AsyncClient(headers={"Authorization": f"Token {s.deepgram_api_key}"}, timeout=20) as c:
        async def tts_once() -> float:
            t0 = time.perf_counter()
            first = None
            async with c.stream("POST", url, json={"text": "Sure, that looks like a red mug."}) as r:
                async for _ in r.aiter_bytes():
                    first = first or ms(t0)
            return first or -1

        await tts_once()  # open both connections
        await try_llm(s, msgs, llm)
        for gap in GAPS:
            await asyncio.sleep(gap)
            tts = await tts_once()
            ok, ttft, _ = await try_llm(s, msgs, llm)
            print(f"{gap:>7} {tts:>14.0f} ms {ttft or -1:>15.0f} ms")
    await llm.close()
    print("If the numbers jump after some idle time, the server is closing idle connections:\n"
          "the app now re-opens them the moment you start speaking, so that cost is hidden.\n")


async def flux_probe(s, wav: Path) -> None:
    from websockets.asyncio.client import connect

    url = FluxTurnProcessor(None, s, None).url  # type: ignore[arg-type]
    print("Flux probe")
    print("  url:", url.split("?")[0], "?", url.split("?")[1])
    x, sr = read_wav_mono16(str(wav))
    x = resample(x, sr, 16000) if sr != 16000 else x
    x = np.concatenate([np.zeros(8000, np.float32), x, np.zeros(16000 * 4, np.float32)])  # 0.5 s lead, 4 s tail
    speech_end = (8000 + (len(x) - 8000 - 64000)) / 16000
    print(f"  sending {wav.name}: speech ends at {speech_end:.2f} s, then 4 s of silence")
    t0 = time.perf_counter()
    try:
        async with connect(url, additional_headers={"Authorization": f"Token {s.deepgram_api_key}"}, open_timeout=10) as ws:
            print(f"  connected in {ms(t0):.0f} ms")

            async def sender():
                start = time.perf_counter()
                for i in range(0, len(x), 512):
                    await ws.send(float32_to_pcm16(x[i : i + 512]))
                    target = start + (i + 512) / 16000
                    await asyncio.sleep(max(0, target - time.perf_counter()))
                await ws.send(json.dumps({"type": "CloseStream"}))

            send_task = asyncio.create_task(sender())
            start = time.perf_counter()
            n = 0
            try:
                async for raw in ws:
                    t = time.perf_counter() - start
                    if isinstance(raw, bytes):
                        continue
                    m = json.loads(raw)
                    n += 1
                    kind = m.get("type")
                    ev = m.get("event", "")
                    text = (m.get("transcript") or "")[:60]
                    rel = f"{(t - speech_end) * 1000:+.0f} ms vs speech end"
                    print(f"  {t:6.2f}s  {kind:10s} {ev:15s} {rel:24s} {text!r}" if kind == "TurnInfo"
                          else f"  {t:6.2f}s  {kind}: {json.dumps(m)[:200]}")
            except Exception as e:
                print("  connection closed:", e)
            send_task.cancel()
            if n == 0:
                print("  NO messages came back. Copy this output to Claude.")
    except Exception as e:
        print("  could not connect:", e)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flux", action="store_true")
    ap.add_argument("--idle", action="store_true")
    ap.add_argument("--wav", default="")
    a = ap.parse_args()
    s = get_settings()
    both = not (a.flux or a.idle)
    if a.idle or both:
        await idle_test(s)
    if a.flux or both:
        audio_dir = Path(__file__).resolve().parent.parent / "bench" / "data" / "audio"
        wav = Path(a.wav) if a.wav else next(iter(sorted(audio_dir.glob("*.wav"))), None)
        if wav is None:
            print("Run `python -m bench.make_test_assets` first (it records the test questions).")
            return
        await flux_probe(s, wav)


if __name__ == "__main__":
    asyncio.run(main())
