"""Phase 3 + 4 benchmark: TTFAB over many runs, visual-verbal accuracy, barge-in.

    python -m bench.run_latency_bench --runs 30            # spoken questions (needs make_test_assets)
    python -m bench.run_latency_bench --runs 30 --text     # typed questions (isolates VLM+TTS)
    python -m bench.run_latency_bench --barge-in 10        # also run 10 barge-in trials

Start the server first (python -m app). Each run shows the case's image(s) on
the simulated webcam, "speaks" the question on the simulated microphone in
real time, and measures on the client clock:

  client TTFAB = first audio byte received - moment the last voiced mic frame was sent

(The browser UI additionally includes speaker output latency.) The server's own
breakdown (VAD, ASR, VLM, TTS...) is collected from its `metrics` messages.
Results: bench/results/latency_<timestamp>.{json,csv,md,png}
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from app.audio import float32_to_pcm16, read_wav_mono16, resample
from bench.assets import CASES, DATA, HARD_CASES, synthetic_speech, write_images
from bench.client import BenchClient, first_voiced_frame, now_ms

RESULTS = Path(__file__).resolve().parent / "results"
STAGES = ["vad_pause_ms", "asr_finalize_ms", "llm_ttft_ms", "first_chunk_ms", "tts_ttfb_ms"]


def load_audio(case_id: str) -> tuple[bytes, bool]:
    p = DATA / "audio" / f"{case_id}.wav"
    if p.exists():
        x, sr = read_wav_mono16(str(p))
        if sr != 16000:
            x = resample(x, sr, 16000)
        return float32_to_pcm16(x), True
    return float32_to_pcm16(np.concatenate([np.zeros(4800, np.float32), synthetic_speech(1.4)])), False


def load_image(name: str) -> bytes:
    return (DATA / name).read_bytes()


def retry_tag(row: dict) -> str:
    n = row.get("llm_retries") or 0
    tags = [f"retried x{n}"] if n else []
    if row.get("answer_fallback"):
        tags.append("fast model unavailable")
    if row.get("restarted_for_new_view"):
        tags.append("restarted: scene changed")
    if row.get("escalated"):
        tags.append("looked again at the picture")
    return "".join(f" [{x}]" for x in tags)


async def show_images(client: BenchClient, images: list, t0: float) -> None:
    """Switch the simulated webcam between images at the given offsets (seconds)."""
    for name, at in images:
        delay = t0 + at - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        client.image = load_image(name)


async def finish_playback(client: BenchClient, tid: int, t_first: float | None) -> None:
    """Pretend to play the reply (so the server's 'bot speaking' state is realistic)."""
    if t_first is not None:
        end = t_first + client.audio_ms(tid) + 200
        await asyncio.sleep(max(0.0, (end - now_ms()) / 1000))
    await client.send_json({"type": "playback_ended", "turn_id": tid})
    await asyncio.sleep(0.6)


async def run_turn(client: BenchClient, case: dict, text_mode: bool, timeout: float = 20.0) -> dict:
    since = len(client.events)
    t_show = time.monotonic()
    imgs = asyncio.create_task(show_images(client, case["images"], t_show))
    row: dict = {"case": case["id"], "mode": "text" if text_mode else "audio"}
    if text_mode:
        await asyncio.sleep(case["images"][-1][1] + 1.0)
        t_ref = now_ms()
        await client.send_json({"type": "text_input", "text": case["question"]})
    else:
        await asyncio.sleep(1.0)  # let a few frames arrive first
        pcm, real = load_audio(case["id"])
        row["real_speech"] = real
        client.say(pcm)
        t_ref = None
    got = await client.wait_for(lambda e: e["type"] == "turn_start", timeout, since)
    imgs.cancel()
    if got is None:
        row["error"] = ("no turn_start (VAD/ASR heard nothing?) - against a mock server, start it with "
                            "VAD_PROVIDER=energy: the synthetic test speech is not real speech, so Silero ignores it")
        return row
    _, ts = got
    tid = ts["turn_id"]
    row.update(turn_id=tid, user_text=ts["user_text"], speculative=ts["speculative"], frames=ts["frames"],
               vision=ts.get("vision", "images"))  # "description" = answered from the describe-ahead text
    if not text_mode:
        t_ref = client.sent_audio.get(ts["speech_end_seq"])
    t_first = await client.wait_audio(tid, timeout)
    if t_first is not None and t_ref is not None:
        row["client_ttfab_ms"] = round(t_first - t_ref, 1)
        if tid in client.first_sound:
            row["client_first_sound_ms"] = round(client.first_sound[tid] - t_ref, 1)
        await client.send_json({"type": "client_metrics", "turn_id": tid, "e2e_ttfab_ms": row["client_ttfab_ms"]})
    end = await client.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] == tid, timeout, since)
    if end and end[1].get("error"):
        row["error"] = end[1]["error"]
    text = client.bot_text(tid)
    row["bot_text"] = text
    row["correct"] = any(k.lower() in text.lower() for k in case["expect"])
    await asyncio.sleep(0.3)
    m = [e for _, e in client.events[since:] if e.get("type") == "metrics" and e.get("turn_id") == tid]
    if m:
        last = m[-1]
        for k in ["ttfab_server_ms", "first_sound_server_ms", "ttfab_after_endpoint_ms", "vad_endpoint_ms", "speculative_head_start_ms", "frames_in_window"] + STAGES:
            row[k] = last.get(k)
        row["llm_retries"] = last.get("llm_retries") or 0  # model requests retried after a rate limit (429) / overload
        row["answer_fallback"] = bool(last.get("answer_fallback"))  # fast model failed: the vision model answered
        row["restarted_for_new_view"] = bool(last.get("restarted_for_new_view"))  # scene changed before confirmation
        row["escalated"] = bool(last.get("escalated"))  # description lacked the detail: answered from the picture
        if last.get("vision_path"):  # final path (a turn can switch to the description after it started)
            row["vision_path"] = last["vision_path"]
            row["vision"] = "description" if last["vision_path"].startswith("description") else "images"
    await finish_playback(client, tid, t_first)
    return row


async def run_barge_in(client: BenchClient, case: dict, interrupt_pcm: bytes, onset_frame: int) -> dict:
    since = len(client.events)
    client.image = load_image(case["images"][-1][0])
    await asyncio.sleep(0.8)
    pcm, _ = load_audio(case["id"])
    client.say(pcm)
    row: dict = {"case": case["id"]}
    got = await client.wait_for(lambda e: e["type"] == "turn_start", 20, since)
    if got is None:
        return {**row, "error": "no turn"}
    tid = got[1]["turn_id"]
    if await client.wait_audio(tid, 20) is None:
        return {**row, "error": "no audio"}
    await asyncio.sleep(0.4)  # bot is talking now; interrupt it
    first_seq = client.say(interrupt_pcm)
    onset_seq = first_seq + onset_frame
    got = await client.wait_for(lambda e: e["type"] == "interrupt" and e["turn_id"] == tid, 5, since)
    if got is None:
        return {**row, "error": "not interrupted"}
    t_int, _ = got
    await client.send_json({"type": "playback_stopped", "turn_id": tid, "client_stop_ms": 0, "played_ms": 0})
    if onset_seq in client.sent_audio:
        row["onset_to_interrupt_recv_ms"] = round(t_int - client.sent_audio[onset_seq], 1)
    await asyncio.sleep(0.5)
    m = [e for _, e in client.events[since:] if e.get("type") == "metrics" and e.get("turn_id") == tid]
    if m:
        for k in ("barge_detect_ms", "barge_cancel_ms", "barge_client_ack_ms"):
            row[k] = m[-1].get(k)
    # the interruption itself becomes the next turn; let it finish
    nxt = await client.wait_for(lambda e: e["type"] == "turn_end" and e["turn_id"] > tid, 20, since)
    if nxt:
        await finish_playback(client, nxt[1]["turn_id"], client.first_audio.get(nxt[1]["turn_id"]))
    return row


def stats(vals: list[float]) -> dict:
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return {}
    a = np.asarray(vals)
    return {
        "n": len(vals),
        "mean": round(float(a.mean()), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "min": round(float(a.min()), 1),
        "max": round(float(a.max()), 1),
        "std": round(float(a.std()), 1),
    }


def write_report(rows: list[dict], barge: list[dict], health: dict, tag: str, cases: list[dict] | None = None) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = RESULTS / f"latency_{tag}"
    ok = [r for r in rows if "error" not in r]
    summary = {k: stats([r.get(k) for r in ok]) for k in ["client_ttfab_ms", "client_first_sound_ms", "ttfab_server_ms", "first_sound_server_ms", "ttfab_after_endpoint_ms", "vad_endpoint_ms", "speculative_head_start_ms"] + STAGES}
    acc = {c["id"]: None for c in (cases or CASES)}
    for cid in acc:
        rs = [r for r in ok if r["case"] == cid]
        acc[cid] = f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "-"
    total_correct = sum(r["correct"] for r in ok)
    barge_summary = {k: stats([b.get(k) for b in barge if "error" not in b]) for k in ("onset_to_interrupt_recv_ms", "barge_detect_ms", "barge_cancel_ms", "barge_client_ack_ms")}
    result = {"providers": health.get("providers"), "runs": rows, "summary": summary, "accuracy": acc, "barge_in": barge, "barge_summary": barge_summary}
    base.with_suffix(".json").write_text(json.dumps(result, indent=2))
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Latency benchmark ({tag})", "", f"Providers: `{json.dumps(health.get('providers'))}`", ""]
    lines += [f"Runs: {len(rows)} ({len(rows) - len(ok)} failed). Visual-verbal accuracy: **{total_correct}/{len(ok)}**", ""]
    retried = [r for r in ok if r.get("llm_retries")]
    lines += [f"Model requests retried after a rate limit / overload (429/503): {len(retried)} of {len(ok)} questions"
              + (f" ({', '.join(str(r['case']) for r in retried)})" if retried else ""), ""]
    fell_back = [r for r in ok if r.get("answer_fallback")]
    if fell_back:
        lines += [f"Fast answer model unavailable (rate limit / error), so the vision model answered from the picture: "
                  f"{len(fell_back)} of {len(ok)} questions", ""]
    looked = [r for r in ok if r.get("escalated")]
    if looked:
        lines += [f"Description lacked what the question needed, so the picture was sent (look again): {len(looked)} of "
                  f"{len(ok)} questions ({', '.join(str(r['case']) for r in looked)})", ""]
    restarted = [r for r in ok if r.get("restarted_for_new_view")]
    if restarted:
        lines += [f"Replies restarted because the scene changed before the end of the question: {len(restarted)}", ""]
    paths = collections.Counter(r.get("vision", "images") for r in ok)
    if paths.get("description"):
        lines += [f"Answered from: {', '.join(f'{k} {v}' for k, v in paths.items())} "
                  "(description = the describe-ahead text of the current view; images = the picture itself)", ""]
    lines += ["| metric (ms) | n | mean | p50 | p90 | p95 | min | max |", "|---|---|---|---|---|---|---|---|"]
    for k, st in summary.items():
        if st:
            lines.append(f"| {k} | {st['n']} | {st['mean']} | {st['p50']} | {st['p90']} | {st['p95']} | {st['min']} | {st['max']} |")
    lines += ["", "Accuracy per case: " + ", ".join(f"{k} {v}" for k, v in acc.items()), ""]
    if barge:
        lines += ["## Barge-in", "", "| metric (ms) | n | mean | p50 | p95 | max |", "|---|---|---|---|---|---|"]
        for k, st in barge_summary.items():
            if st:
                lines.append(f"| {k} | {st['n']} | {st['mean']} | {st['p50']} | {st['p95']} | {st['max']} |")
        lines += ["", "*barge_detect_ms* = speech onset → VAD confirms (the min-speech window); *barge_cancel_ms* = detection → LLM+TTS tasks cancelled; *barge_client_ack_ms* = detection → client's 'stopped' ack received (includes a network round trip)."]
    base.with_suffix(".md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        vals = [r["client_ttfab_ms"] for r in ok if r.get("client_ttfab_ms") is not None]
        if vals:
            axes[0].plot(range(1, len(vals) + 1), vals, "o-", color="#2a7f9e")
            axes[0].axhline(500, color="#d9534f", ls="--", label="500 ms target")
            axes[0].set_title("Client TTFAB per run")
            axes[0].set_xlabel("run")
            axes[0].set_ylabel("ms")
            axes[0].legend()
        means = [summary[k]["mean"] if summary.get(k) else 0 for k in STAGES]
        axes[1].barh(STAGES[::-1], means[::-1], color="#3fb6a8")
        axes[1].set_title("Mean stage latency (ms)")
        fig.tight_layout()
        fig.savefig(base.with_suffix(".png"), dpi=120)
    except Exception as e:  # charts are optional
        print("chart skipped:", e)
    return base


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--text", action="store_true", help="send typed questions instead of audio")
    ap.add_argument("--barge-in", type=int, default=0, help="number of barge-in trials")
    ap.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    ap.add_argument("--hard", action="store_true", help="the harder question set (left/right, small text, counting 6, "
                    "partly hidden, clutter, dim light, memory across turns)")
    ap.add_argument("--gap", type=float, default=0.0, help="extra seconds between runs (free API tiers are rate-limited)")
    ap.add_argument("--strict", action="store_true", help="exit with an error if any run fails or barge-in exceeds 150 ms (for CI)")
    args = ap.parse_args()

    if not (DATA / "small_sign.jpg").exists():
        write_images()
    pool = HARD_CASES if args.hard else CASES
    cases = [c for c in pool if not args.cases or c["id"] in args.cases.split(",")]
    import httpx

    http_base = args.url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]
    try:
        health = httpx.get(f"{http_base}/api/health", timeout=5).json()
    except Exception:
        health = {}
    rows, barge = [], []
    async with BenchClient(args.url) as client:
        for i in range(args.runs):
            case = cases[i % len(cases)]
            row = await run_turn(client, case, args.text)
            rows.append(row)
            if args.gap:
                await asyncio.sleep(args.gap)
            print(
                f"[{i + 1}/{args.runs}] {case['id']:<13} client={row.get('client_ttfab_ms')}ms server={row.get('ttfab_server_ms')}ms "
                f"llm={row.get('llm_ttft_ms')} tts={row.get('tts_ttfb_ms')} correct={row.get('correct')} {'[desc]' if row.get('vision') == 'description' else ''}{retry_tag(row)}{row.get('error', '')}"
            )
        if args.barge_in:
            ipcm, _ = load_audio("interrupt")
            onset = first_voiced_frame(ipcm)
            for i in range(args.barge_in):
                b = await run_barge_in(client, cases[i % len(cases)], ipcm, onset)
                barge.append(b)
                print(f"[barge {i + 1}/{args.barge_in}] {b}")
    tag = time.strftime("%Y%m%d-%H%M%S") + ("-text" if args.text else "") + ("-hard" if args.hard else "")
    base = write_report(rows, barge, health, tag, cases)
    print("\n" + base.with_suffix(".md").read_text())
    print(f"saved {base}.{{json,csv,md,png}}")
    if args.strict:
        failed = [r for r in rows if "error" in r]
        slow = [b for b in barge if (b.get("barge_cancel_ms") or 0) > 150]
        if failed or slow or not rows:
            print(f"STRICT: {len(failed)} failed runs, {len(slow)} barge-ins over 150 ms")
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
