"""Ablation study: measure what each latency fix is worth, one switch at a time.

    python -m bench.run_ablation --runs 12            # real providers from your .env
    python -m bench.run_ablation --runs 6 --mock      # offline sanity check

For every configuration below the script starts a fresh server with those
settings (on its own port), runs the same spoken questions through the
benchmark client, stops the server, and finally writes ONE comparison table:
bench/results/ablation_<time>.md (+ .json). That table is the "before -> after"
evidence for the report.

Edit CONFIGS to try your own ideas. Each entry: (name, {SETTING: value}).
Settings are the same environment variables as in .env.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench.assets import CASES, DATA, write_images
from bench.client import BenchClient
from bench.run_latency_bench import RESULTS, run_turn, stats

# Every row sets EVERY knob, so values in your .env can't leak into a row
# (an earlier version left the image resolution to .env, which made rows 1-2 low-res too).
_OFF = {
    "TURN_DETECTOR": "vad", "VAD_EAGER_PAUSE_MS": "0", "VLM_MEDIA_RESOLUTION": "high", "VISION_MAX_FRAMES_PER_TURN": "3",
    "SPECULATE_ON_INTERIM": "false", "VISION_MODE": "images", "ANSWER_PROVIDER": "", "ANSWER_MODEL": "",
    "FLUX_COMMIT_ON_EAGER": "false", "ACK_ENABLED": "false",
}
# (name, change, carry) - carry=False rows are variants of the row above that later rows don't inherit
_STEPS: list[tuple[str, dict[str, str], bool]] = [
    ("baseline (wait for the full pause)", {}, True),
    ("+ speculative start at the pause", {"VAD_EAGER_PAUSE_MS": "160"}, True),
    ("+ low-res images (2 x 280 tokens)", {"VLM_MEDIA_RESOLUTION": "low", "VISION_MAX_FRAMES_PER_TURN": "2"}, True),
    ("+ Flux turn detection", {"TURN_DETECTOR": "flux"}, True),
    ("+ think while listening (live transcript)", {"SPECULATE_ON_INTERIM": "true"}, True),
    ("+ describe ahead (text-only question)", {"VISION_MODE": "describe"}, True),
    ("+ fast text model answers (Groq)", {"ANSWER_PROVIDER": "groq", "ANSWER_MODEL": "llama-3.1-8b-instant"}, True),
    ("variant: speak at Flux early end-of-turn", {"FLUX_COMMIT_ON_EAGER": "true"}, False),
    ("variant: instant acknowledgment (first sound only)", {"ACK_ENABLED": "true"}, False),
]


def _vlm_label(args) -> str:
    from app.config import get_settings
    from app.llm import groq_settings

    s = get_settings()
    if args.mock:
        return "mock"
    if args.groq or s.vlm_provider == "groq":
        return f"Groq {groq_settings(s).vlm_model}"
    return f"{s.vlm_provider} {s.vlm_model}"


def _cumulative(steps):
    out, cur = [], dict(_OFF)
    for name, change, carry in steps:
        row = {**cur, **change}
        out.append((name, dict(row)))
        if carry:
            cur = row
    return out


CONFIGS: list[tuple[str, dict[str, str]]] = _cumulative(_STEPS)
MOCK = {"ASR_PROVIDER": "mock", "VLM_PROVIDER": "mock", "TTS_PROVIDER": "mock", "VAD_PROVIDER": "energy"}
KEYS = ["client_ttfab_ms", "client_first_sound_ms", "ttfab_server_ms", "first_sound_server_ms", "llm_ttft_ms", "tts_ttfb_ms", "vad_endpoint_ms"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(env_overrides: dict[str, str], port: int) -> subprocess.Popen:
    env = {**os.environ, **env_overrides, "PORT": str(port), "HOST": "127.0.0.1", "LOG_LEVEL": "WARNING"}
    proc = subprocess.Popen([sys.executable, "-m", "app"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 40
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited: {proc.stderr.read().decode(errors='replace')[-800:]}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1).status_code == 200:
                return proc
        except Exception:
            time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("server did not start in 40 s")


async def bench_config(port: int, runs: int, text_mode: bool, gap: float = 0.0) -> list[dict]:
    rows = []
    async with BenchClient(f"ws://127.0.0.1:{port}/ws") as client:
        await asyncio.sleep(1.0)  # let connections warm up, like a real session
        for i in range(runs):
            row = await run_turn(client, CASES[i % len(CASES)], text_mode)
            rows.append(row)
            if gap:
                await asyncio.sleep(gap)
            wrong = "" if row.get("correct", True) else f" WRONG ({row['case']}): {row.get('bot_text', '')[:60]!r}"
            print(f"    run {i + 1}/{runs}: answer={row.get('client_ttfab_ms')} ms first sound={row.get('client_first_sound_ms')} ms {row.get('error', '')}{wrong}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--mock", action="store_true", help="offline: mock providers + energy VAD")
    ap.add_argument("--text", action="store_true", help="typed questions (skips VAD/ASR/turn detection)")
    ap.add_argument("--only", default="", help="comma-separated config indexes to run, e.g. 0,1,2")
    ap.add_argument("--groq", action="store_true", help="use Groq as the vision model in every row (GROQ_API_KEY in .env)")
    ap.add_argument("--gap", type=float, default=0.0, help="extra seconds between runs (free tiers limit requests/tokens per minute)")
    args = ap.parse_args()
    if not (DATA / "red_circle.jpg").exists():
        write_images()
    chosen = [c for i, c in enumerate(CONFIGS) if not args.only or str(i) in args.only.split(",")]
    results = []
    from app.config import get_settings

    cfg = get_settings()
    has_groq = bool(cfg.groq_api_key) or cfg.vlm_api_key.startswith("gsk_")
    for name, overrides in chosen:
        env = {**overrides, **(MOCK if args.mock else {}), **({"VLM_PROVIDER": "groq"} if args.groq else {})}
        if env.get("ANSWER_PROVIDER") == "groq" and not has_groq:
            if "Groq" in name:
                print(f"skip {name!r}: needs GROQ_API_KEY in .env")
                continue
            env.update(ANSWER_PROVIDER="", ANSWER_MODEL="")  # variants then build on the Gemini-only row
            overrides = {**overrides, "ANSWER_PROVIDER": "", "ANSWER_MODEL": ""}
        if args.mock and env.get("TURN_DETECTOR") == "flux":
            print(f"skip {name!r}: Flux needs a real Deepgram key")
            continue
        print(f"\n== {name}  {overrides}")
        port = free_port()
        proc = start_server(env, port)
        try:
            rows = asyncio.run(bench_config(port, args.runs, args.text, args.gap))
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        ok = [r for r in rows if "error" not in r]
        results.append(
            {
                "config": name,
                "settings": overrides,
                "runs": len(rows),
                "failed": len(rows) - len(ok),
                "accuracy": f"{sum(r.get('correct', False) for r in ok)}/{len(ok)}",
                **{k: stats([r.get(k) for r in ok]) for k in KEYS},
            }
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = time.strftime("%Y%m%d-%H%M%S") + ("-mock" if args.mock else "") + ("-groq" if args.groq else "")
    out = RESULTS / f"ablation_{tag}"
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))

    def cell(r, k):
        st = r.get(k) or {}
        return f"{st['p50']:.0f} / {st['p95']:.0f}" if st else "-"

    lines = [
        f"# Ablation: what each latency fix is worth ({tag})",
        "",
        f"Vision model: {_vlm_label(args)}",
        "",
        "Each row adds one change to the row above. Values are p50 / p95 in ms over the same questions.",
        "*answer* = first audio of the real answer; *first sound* includes the acknowledgment clip.",
        "",
        "| configuration | answer, client | first sound, client | answer, server | VLM first token | TTS first audio | accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['config']} | {cell(r, 'client_ttfab_ms')} | {cell(r, 'client_first_sound_ms')} | {cell(r, 'ttfab_server_ms')} "
            f"| {cell(r, 'llm_ttft_ms')} | {cell(r, 'tts_ttfb_ms')} | {r['accuracy']} |"
        )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nsaved {out}.md and .json")


if __name__ == "__main__":
    main()
