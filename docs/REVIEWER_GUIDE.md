# Reviewer quick check

One page: for each scoring criterion, where the evidence is and how to reproduce it.
The full write-up is `docs/REPORT.pdf`; the demo video link is in the submission text.

## 1. Without any API keys (about 5 minutes)

```bash
pip install -r requirements.txt
python -m pytest -q                      # expected: 70 passed
python -m bench.eval_vad                 # VAD vs. energy baseline, noise levels -> bench/results/vad_eval.md
python -m bench.eval_frame_filter        # frame filter vs. uniform sampling -> bench/results/frame_filter.md
```

Whole pipeline offline with mock providers (checks the plumbing, not real latency):

```bash
ASR_PROVIDER=mock VLM_PROVIDER=mock TTS_PROVIDER=mock VAD_PROVIDER=energy python -m app   # then open http://localhost:8000
python -m bench.run_latency_bench --runs 6 --barge-in 2                                   # in a second terminal
```

Or `docker compose up` (CI builds this image, starts it and benchmarks it on every push).

## 2. Evidence per criterion

| Criterion (points) | Result (final code, US server) | Saved evidence | Reproduce |
|---|---|---|---|
| Phase 1: transport + VAD (15) | VAD finds 8/8 questions at every noise level down to 5 dB SNR, 0 cut-offs at pauses, 0 false barge-ins/min (energy baseline: 0/8 at 10 dB); malformed/oversized/out-of-order input rejected without ending the session; browser reconnects with history | `bench/results/vad_eval.md`, `tests/test_transport_robustness.py` | `python -m bench.eval_vad` |
| Phase 2: frame filtering (15) | 8 of 450 frames kept, 6/6 scene changes within 0.2 s; each keyframe described in the background (≤70 words) so questions carry text, not pixels | `bench/results/frame_filter.md` | `python -m bench.eval_frame_filter` |
| Phase 3: TTFAB + accuracy (25) | 56 spoken questions in two runs: **p50 266 ms, p90 493 ms**, 51 of 56 under 500 ms; **52 of 56 correct** (the 4 misses: speech recognition heard "shape" as "shake") | `bench/results/final_run1_*.txt`, `final_run2_*.txt` (run 2 = submitted code), `latency_*.json` (one row per question) | needs keys, below |
| Phase 4: barge-in (15) | detection 96 ms after speech onset; generation + speech cancelled 1.2 ms (mean) after detection | `bench/results/final_run1_easy.txt` (Barge-in table) | `... run_latency_bench --barge-in 4` |
| Architecture (15) | independent asyncio tasks talking only through a typed event bus; providers swappable by config; mock for every service | `app/bus.py`, `app/events.py`, `app/session.py`, `docs/ARCHITECTURE.md`, report §2 | — |
| Code, docs, reproducibility (15) | 70 tests, CI (tests, both evaluations, Docker build + benchmark), per-question traces | `.github/workflows/ci.yml`, `tests/`, per-question rows in `bench/results/latency_*.json` (live traces go to `metrics/`, not committed) | `python -m pytest -q` |

## 3. With keys (the real latency numbers)

Needs `DEEPGRAM_API_KEY` and `VLM_API_KEY` (Gemini) in `.env` and a `GROQ_API_KEY`
(free tier: 10 requests/min, 100/day). Run the server **near the AI services** (we used a US
GitHub Codespaces machine; from India each round trip adds ~250 ms).

```bash
python -m scripts.check_providers        # keys work? which route? how fast from here?
python -m scripts.check_limits           # Groq quota left (uses 1 request)
bash scripts/run_fast.sh                 # final configuration
python -m bench.run_latency_bench --runs 12 --gap 8 --barge-in 4          # simple set
python -m bench.run_latency_bench --hard --runs 16 --gap 8               # harder set
python -m scripts.turn_report            # per question: path taken, each stage's time
```

`--gap 8` keeps the benchmark under Groq's 10 requests/minute.

## 4. How TTFAB is measured (and what it does not include)

From the **last voiced audio frame** of the question (Silero VAD) to the **first byte of the answer's
audio at the client**, on the client clock. Questions are streamed in real time (32 ms frames). An answer
can never start before the user has finished: it may be prepared from the live transcript, but its audio
is held until the end of the turn is confirmed. The benchmark client ran on the same machine as the
server, so the user's own network is not included.

## 5. Known limitations (also in the report, §9)

* Free tiers: Groq allows 100 requests/day for this model; heavy testing hits it (the system then answers
  from the picture at once and marks those questions).
* A scene change right before a question can still go to the slower picture path (~0.7–1.6 s).
* Questions about a detail the description left out: the fast model replies LOOK and the picture is sent
  ("look again"), which takes ~1 s instead of ~0.25 s.
* 28 synthetic questions per run; answers keyword-checked and read by hand.
