# Real-Time Multimodal Voice Agent (sub-500 ms video-to-speech streaming)

An event-driven voice assistant that **sees your webcam, listens to your microphone, and talks back**,
streaming every stage so the first audio arrives as fast as possible, and that **stops talking the
instant you interrupt it**.

```
webcam + mic ──WebSocket──► VAD ─► streaming ASR ─┐
   (browser)                                       ├─► VLM (streaming tokens) ─► chunker ─► streaming TTS ──WebSocket──► speaker
               keyframe filter ─► keyframe buffer ─┘          ▲ cancel on barge-in ▲
```

| Requirement | How it's done | Where |
|---|---|---|
| Continuous webcam + mic ingestion via WebSockets | One WebSocket, binary frames: 32 ms PCM16 audio + downscaled JPEG frames; JSON for control | `app/transport.py`, `web/app.js` |
| Voice Activity Detection | Silero VAD (ONNX, 0.3 ms/frame) + a hysteresis state machine with *two* silence thresholds (eager pause / end of turn) | `app/vad.py` |
| Downsample video, keep the important frames, protect the context window | Two-stage filter: browser drops unchanged frames; server keeps a frame only on a real scene change (noise-robust dHash + exposure-normalised local colour grid), at most 2 keyframes per request at low media resolution | `app/vision.py`, `bench/eval_frame_filter.py` |
| Conversational context across turns | Rolling text history (images are not re-sent); interrupted replies are truncated to what the user actually heard | `app/orchestrator.py` |
| Stream audio chunk-by-chunk | VLM tokens → speakable chunks (first chunk cut at the first clause) → streaming TTS → PCM chunks → AudioWorklet playback | `app/chunker.py`, `app/tts/`, `web/playback-worklet.js` |
| TTFAB < 500 ms | The picture is understood while the user is still talking (each new keyframe is described in the background), so a fast text model answers when the question ends; speculative start from the live transcript, warm connections, first phrase streamed to TTS at once | `bash scripts/run_fast.sh`; see [Latency design](#latency-design) |
| Barge-in: cancel generation + playback within 150 ms | VAD keeps listening while the bot talks → cancel the LLM/TTS asyncio tasks, drop queued audio, flush the client's worklet queue | `app/orchestrator.py`, `web/playback-worklet.js` |
| Clean async / event-driven design | Every component is an independent asyncio task that only talks through a typed event bus | `app/bus.py`, `app/events.py`, `app/session.py` |
| Profiling + reproducible benchmarks | Per-turn timestamps from server *and* browser clocks → JSONL, live waterfall in the UI, scripted benchmark client, unit + end-to-end tests, Docker | `app/metrics.py`, `bench/`, `tests/` |

### Evaluation criteria → evidence (where a reviewer can check each point)

Short version with commands: [`docs/REVIEWER_GUIDE.md`](docs/REVIEWER_GUIDE.md). Third-party libraries, licenses and services: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

| Criterion (points) | Measured result | Evidence / how to reproduce |
|---|---|---|
| Phase 1: transport robustness + VAD precision (15) | Silero: 8/8 questions found at every noise level down to 5 dB SNR, 0 cut-offs at 200 ms thinking pauses, 0 false barge-ins/min (energy baseline: 0/8 at 10 dB, 15.7 false barge-ins/min). Client reconnects automatically; malformed/oversized/out-of-order input is rejected without dropping the session | `bench/results/vad_eval.md` (`python -m bench.eval_vad`), `tests/test_transport_robustness.py` |
| Phase 2: frame filtering, compute vs. information (15) | 8 of 450 frames sent (98% fewer), all 6 scene changes caught, max delay 0.2 s; 2 × 280 tokens per question instead of 1,120 per frame | `bench/results/frame_filter.md` (`python -m bench.eval_frame_filter`) |
| Phase 3: pipelined TTFAB over many runs + visual-verbal accuracy (25) | Final design (US server, describe ahead + Groq answers), 56 spoken questions in two runs: **p50 266 ms, p90 493 ms**, 51 of 56 under 500 ms (p95 575 ms); **52 of 56 answers correct**, the 4 misses all one speech-recognition error ("shape" heard as "shake"). Picture-to-Gemini design: 941 ms; laptop baseline: 2681 ms | `bench/results/final_run1_*.txt`, `final_run2_*.txt` (run 2 = submitted code), `ablation_*.md`; `docs/REPORT.pdf` §5 |
| Phase 4: barge-in cancellation time (15) | detection → generation and speech cancelled: 1.2 ms mean (max 1.6) in the final code; detection 96 ms after speech onset; client told to stop 130 ms after onset; 1–2 ms to silence in a real browser | `bench/results/final_run1_easy.txt` (Barge-in table), `python -m bench.run_latency_bench --barge-in 4` |
| Architecture: async, event-driven, decoupled (15) | every component is an independent asyncio task talking only through a typed event bus; providers swappable by config | `app/bus.py`, `app/events.py`, `app/session.py`, `docs/ARCHITECTURE.md` |
| Code quality, docs, reproducibility (15) | 70 automated tests; GitHub CI runs the tests, both evaluations, and builds + starts the Docker image and benchmarks it end to end on every push; offline mock mode needs no keys; per-question report of the path taken (`scripts/turn_report.py`) | `.github/workflows/ci.yml`, `tests/`, `Dockerfile`, `docs/` |

### Latency features (each can be switched on/off and measured)

| feature | setting | what it does |
|---|---|---|
| Speculative start | `VAD_EAGER_PAUSE_MS=160` | starts the reply at a short pause; audio held until the turn is confirmed |
| Low-res images | `VLM_MEDIA_RESOLUTION=low`, `VISION_MAX_FRAMES_PER_TURN=2` | 280 instead of 1,120 tokens per picture on Gemini 3 → faster first token |
| Smart turn detection | `TURN_DETECTOR=flux` | Deepgram Flux ends turns by understanding words, not just silence; local VAD keeps timing + instant barge-in |
| Describe ahead | `VISION_MODE=describe` | each new keyframe is described in the background (~60 words); questions carry that text instead of pictures, so the image work happens before the user finishes talking. Falls back to images if the current view isn't described yet |
| Fast answer model | `ANSWER_PROVIDER=groq`, `ANSWER_MODEL=qwen/qwen3.8-27b` | with describe ahead, a fast *text* model answers from the description (~80 ms to its first word on Groq, thinking off). Start everything at once: `bash scripts/run_fast.sh` |
| Scene changed just before the question | `DESCRIBE_RACE=true` | the picture request starts at once; if the description being written is ready first, the fast model answers from it instead |
| Look again | `DESCRIBE_ESCALATE=true` | if the description doesn't contain what the question needs, the fast model replies `LOOK` (never spoken) and the vision model answers from the picture: ~1 s instead of a wrong answer |
| Reply restarted on a new view | always on | a reply started early (before the end of the question) is thrown away and restarted if the camera view changes before the turn is confirmed, so a stale view is never described |
| Fail fast on rate limits | always on | if the fast model is rate-limited (HTTP 429) or down, the vision model answers from the picture at once (no retry wait) and the fast model is skipped for ~20 s; results mark these turns. Free Groq tier: 10 requests/min, 100/day (`python -m scripts.check_limits`) |
| Two warm speech connections | always on | a reply that was thrown away can no longer delay the next one on the same connection (measured: speech output was ~350 ms in about half the turns, now ~130 ms in all) |
| Auto-exposure | `VISION_AUTO_EXPOSURE=true` | dark keyframes are brightened (same gain on R, G, B, so colours keep their hue) before any model sees them |
| Faster vision model | `VLM_PROVIDER=groq` + `GROQ_API_KEY` | Groq-hosted vision model with reasoning off; compare with `python -m scripts.check_providers --groq` |
| Think while listening | `SPECULATE_ON_INTERIM=true` | starts the reply from the *live* transcript as soon as it reads like a finished sentence; spoken only if the final transcript matches |
| Speak at early end-of-turn | `FLUX_COMMIT_ON_EAGER=true` | with Flux, starts speaking at EagerEndOfTurn (~0.25 s earlier); if you keep talking, the reply is interrupted like a barge-in |
| Instant acknowledgment | `ACK_ENABLED=true` | plays a short "Hmm." if the answer isn't ready; reported separately as *first sound* |
| Ablation runner | `python -m bench.run_ablation` | measures each feature on/off and writes the before → after table |

Research behind these choices, with sources: [`docs/LATENCY_RESEARCH.md`](docs/LATENCY_RESEARCH.md).
Running next to the AI services: [`docs/DEPLOY.md`](docs/DEPLOY.md).
Recording the demo: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

---

## 1. Quick start

You need **Python 3.11 or 3.12** and Chrome or Edge. Everything below works on Windows, macOS and Linux.

### a) Offline "mock" mode: no API keys, tests the whole pipeline

The mock providers fake the AI parts (the "voice" is a sequence of tones, and the mock vision
model only reports the dominant colour it sees), but VAD, streaming, keyframes, barge-in and
metrics are all real.

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:ASR_PROVIDER="mock"; $env:VLM_PROVIDER="mock"; $env:TTS_PROVIDER="mock"
python -m app
```
```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ASR_PROVIDER=mock VLM_PROVIDER=mock TTS_PROVIDER=mock python -m app
```
Open **http://localhost:8000**, click **Start**, allow camera + microphone, and talk.

### b) Real mode (Deepgram for speech, Gemini for vision)

1. Get keys: [Deepgram](https://console.deepgram.com) (speech-to-text + text-to-speech; free starting credit) and
   [Google AI Studio](https://aistudio.google.com/apikey) (Gemini).
2. `copy .env.example .env` (Windows) or `cp .env.example .env`, then paste both keys.
3. Check the keys and find the fastest model **from your network**:
   ```bash
   python -m scripts.check_providers --models gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash
   ```
   For Google keys (new ones start with `AQ.`) the script tries every way of calling Gemini
   (OpenAI-compatible endpoint with `Bearer` or `x-goog-api-key` auth, the native Gemini API,
   Vertex AI express mode) and prints the exact `.env` lines for the route that works.
   Put the fastest model in `VLM_MODEL`. At the end it prints a **latency doctor**: your measured
   round trip, model first-token time and TTS first-byte time added up into a predicted TTFAB, with
   the single biggest fix for your setup.
4. `python -m app`, then open http://localhost:8000. (No webcam, or it's busy in another app? The page
   falls back to voice-only and says so.)

Any OpenAI-compatible vision endpoint works (OpenAI, Groq, OpenRouter, a local vLLM/Ollama server):
set `VLM_BASE_URL`, `VLM_API_KEY`, `VLM_MODEL` (and `VLM_REASONING_EFFORT=` empty if the provider
doesn't support it).

### c) Docker

```bash
docker compose up --build                       # real mode, reads .env
docker compose --profile mock up --build agent-mock   # offline mode
```

> Browsers only allow camera/mic on `localhost` or HTTPS. To use it from another device, put it behind HTTPS.

---

## 2. Using it

* Speak normally and pause. The badge shows *listening → you are speaking → thinking → bot speaking*.
* **Interrupt** the bot mid-sentence: it stops, and answers your new question.
* Hold objects up to the camera, show text, change the scene: the model always receives the current view.
* The right panel shows, for every turn, a **latency waterfall** (VAD, ASR, VLM first token, first chunk,
  TTS first audio, client playback) against the 500 ms target line, plus p50/p95 for the session.
* The type-in box sends a question without the microphone (useful for debugging and accuracy tests).
* Use **headphones** for barge-in demos. Without them the browser's echo cancellation has to stop
  the bot from hearing itself (barge-in thresholds are stricter while the bot speaks for this reason).

---

## 3. Benchmarks

```bash
# 1. test inputs: images with known content + spoken questions synthesized by your TTS provider
python -m bench.make_test_assets                # (offline: --tts synthetic)

# 2. with the server running: N spoken turns + barge-in trials
#    (offline/mock server: start it with VAD_PROVIDER=energy, because the synthetic test speech
#     is not real speech and Silero rightly ignores it; with real providers use the generated .wav questions)
python -m bench.run_latency_bench --runs 30 --barge-in 10
python -m bench.run_latency_bench --runs 30 --text      # typed questions: isolates VLM + TTS
python -m bench.run_latency_bench --runs 30 --gap 2     # free API tier? pace the runs (429s are also retried)

# 1b. Phase 1: how precise is the voice detector? (Silero vs energy, clean and noisy, false barge-ins)
python -m bench.eval_vad

# 2b. what is each fix worth? (each row adds one change; writes one comparison table)
python -m bench.run_ablation --runs 12

# 3. Phase 2: compute saved vs. visual information retained
python -m bench.eval_frame_filter               # synthetic scenario with ground truth
python -m bench.eval_frame_filter --video clip.mp4   # your own webcam recording (pip install opencv-python)

# unit + end-to-end tests (offline)
python -m pytest -q
```

Results are written to `bench/results/` as `.md` / `.json` / `.csv` / `.png`. Every live turn is also
logged to `metrics/session-*.jsonl`, and `GET /api/metrics` returns p50/p90/p95 across all turns.

### Results

**Phase 2: frame filter** (`bench/eval_frame_filter.py`: 90 s synthetic webcam at 5 fps, 5 scene changes,
plus three distractors: camera shake, a lighting change and a person walking through):

| policy | images/min | scene changes captured | captured within 1 s | mean delay | freshness* |
|---|---|---|---|---|---|
| send every frame (5 fps) | 300 | 6/6 | 6/6 | 0.0 s | 100 % |
| uniform 1 fps | 60 | 6/6 | 6/6 | 0.13 s | 99.0 % |
| uniform every 5 s | 12 | 6/6 | 2/6 | 2.8 s | 79.6 % |
| **adaptive (ours, thr 0.12)** | **5.3** | **6/6** | **6/6** | **0.1 s** | **99.3 %** |

\* share of time the newest keyframe shows the current scene. The adaptive filter matches 1-fps
sampling with **11× fewer images** (56× fewer than sending every frame), ignores noise, shake and
lighting, and per turn the model gets ≤ 2 images instead of ~20 frames. With `VLM_MEDIA_RESOLUTION=low` that is
2 × 280 = 560 image tokens instead of 20 × 1,120 = 22,400 at Gemini 3's default resolution.
Feature extraction costs 0.3 ms per frame.

**Phase 3/4: latency and accuracy of the final design** (US GitHub Codespaces machine, test client on the same
machine, so the user's own network is not included; `bash scripts/run_fast.sh`, then
`python -m bench.run_latency_bench --runs 12 --gap 8 --barge-in 4` and `--hard --runs 16 --gap 8`).
Two runs: run 1 = final design, run 2 = the submitted code (adds "look again", which never triggered):

| metric | run 1 (28 questions) | run 2, submitted code (28) | both runs (56) |
|---|---|---|---|
| TTFAB, client clock (last voiced frame → first answer audio byte), p50 / p95 | 223 / 493 ms | 294 / 593 ms | **266 / 575 ms** (p90 493) |
| questions under 500 ms | 27/28 | 24/28 | **51/56** |
| answered from the background description | 27/28 | 28/28 | 55/56 |
| fast model's first word, p50 | ~84 ms | ~90 ms | |
| speech (TTS) first audio, p50 | ~118 ms | ~117 ms | |
| correct (read by hand) | 26/28 clean, 28/28 by keyword | 26/28 | **52/56** |
| barge-in: detection → generation + speech cancelled | 1.2 ms mean, 1.6 ms max (4 trials) | (code unchanged) | |

All 4 wrong answers are the colour question, whose synthetic voice speech recognition hears as "shake" instead of "shape".
How each design step changed the numbers, and the honest caveats (rate limits, location, a misheard word): `docs/REPORT.pdf`, Section 5.

---

## 4. Latency design

A cascaded pipeline only feels instant if **nothing waits for anything it doesn't need**:

1. **Everything streams.** The ASR transcribes while you speak, the VLM streams tokens, the TTS starts
   on the first clause, and the client plays 20–50 ms PCM chunks as they arrive.
2. **Speculative turn-taking.** After 160 ms of silence the VAD reports a *pause*. The ASR finalizes and the
   reply starts generating immediately, but its audio is **held back** until 320 ms of silence confirms
   the turn is over. If you keep talking, the speculative reply is silently discarded. So the end-of-turn
   wait and the model latency overlap instead of adding up.
3. **Warm connections.** Shared HTTP/2 keep-alive clients plus a warm-up ping every 20 s, so no turn
   pays a TCP+TLS handshake. Deepgram ASR uses one persistent WebSocket.
4. **No work on the hot path.** Keyframes are resized and base64-encoded when they are *kept*, not when a
   question is asked. VAD inference is 0.3 ms.
5. **Aggressive first chunk.** The first TTS request is cut at the first clause (≥ 3 words) or after 10 words; later
   chunks are whole sentences (better prosody, and they have the first chunk's playback time to catch up).
6. **The prompt asks for the answer first**, in 1–3 short spoken sentences.

The budget: `TTFAB ≈ max(end-of-turn wait, pause + ASR finalize + VLM TTFT + first chunk + TTS TTFB) + network`.

**How latency is measured** (all in `app/metrics.py`):
* `client_e2e_ttfab_ms`: on the **browser's clock**, from the capture time of the last voiced mic frame (the
  server tells the client its sequence number) to the moment the first bot sample is rendered by the
  AudioWorklet. Includes both network directions. The UI separately reports the device's output latency.
* `ttfab_server_ms`: on the server clock, from arrival of the last voiced frame to the first audio byte sent.
* `first_sound_server_ms` / `client_e2e_first_sound_ms`: the same, but counting the instant acknowledgment clip
  (only differs when `ACK_ENABLED=true`). TTFAB always means the real answer.
* Stage breakdown: `vad_pause_ms`, `asr_finalize_ms`, `llm_ttft_ms`, `first_chunk_ms`, `tts_ttfb_ms`,
  `vad_endpoint_ms`, `speculative_head_start_ms`.
* Barge-in: `barge_detect_ms` (speech onset → VAD confirms), `barge_cancel_ms` (→ LLM/TTS tasks cancelled),
  `barge_client_ack_ms` (→ client confirms playback flushed; includes a network round trip, so it's an upper bound).

> **Network matters.** Each cloud call costs at least one round trip. From India to US-hosted APIs
> that is ~200–250 ms per call, which alone can exceed the budget. The server-side and stage numbers
> show exactly where the time goes; run the server close to the APIs (or use regional endpoints /
> local models) to approach the target.

---

## 5. Configuration

All settings are in `app/config.py` and can be set in `.env`. The most useful:

| setting | default | effect |
|---|---|---|
| `VAD_EAGER_PAUSE_MS` | 160 | silence before speculative generation starts |
| `VAD_END_SILENCE_MS` | 320 | silence before the turn is final (lower = faster, but may cut you off) |
| `BARGE_IN_MIN_SPEECH_MS` / `BARGE_IN_THRESHOLD` | 128 / 0.6 | how much speech interrupts the bot |
| `VISION_CHANGE_THRESHOLD` | 0.12 | scene-change sensitivity (see eval) |
| `VISION_MAX_FRAMES_PER_TURN` | 3 | images attached per request |
| `VLM_MODEL`, `VLM_REASONING_EFFORT` | flash-lite, minimal | speed vs. quality |
| `ASR_PROVIDER` / `TTS_PROVIDER` / `VLM_PROVIDER` | deepgram / deepgram / openai | `mock` for offline; `VLM_PROVIDER=gemini` = Google's native API |
| `VLM_AUTH_HEADER` | bearer | `x-goog-api-key` for Google keys rejected as `Bearer` |

---

## 6. Project structure

```
app/
  main.py           FastAPI app: serves web/, /ws, /api/health, /api/metrics
  session.py        wires one connection into independent components
  bus.py events.py  typed publish/subscribe event bus
  transport.py      WebSocket protocol (ingestion + rendering)
  vad.py            Silero VAD + turn-taking state machine          (Phase 1)
  flux.py           Deepgram Flux turn detection (TURN_DETECTOR=flux)
  ack.py            instant acknowledgment clips (ACK_ENABLED=true)
  asr/              Deepgram streaming | OpenAI-compatible Whisper | mock
  vision.py         keyframe selection + buffer                      (Phase 2)
  orchestrator.py   speculative turns, VLM→chunker→TTS, barge-in    (Phases 3, 4)
  llm/              OpenAI-compatible + native Gemini streaming clients, mock
  tts/              Deepgram / OpenAI-compatible streaming TTS, mock
  chunker.py        token stream → speakable chunks
  metrics.py        per-turn latency records, aggregation
web/                browser client (AudioWorklet capture/playback, UI)
bench/              benchmark client, assets, latency + frame-filter evaluation
tests/              unit tests + end-to-end tests over a real WebSocket
docs/               architecture, code walkthrough (with interview Q&A), report template,
                    demo-video script, deployment guide, latency research
```

## 7. Troubleshooting

* **The bot interrupts itself:** use headphones, or raise `BARGE_IN_THRESHOLD` / `BARGE_IN_MIN_SPEECH_MS`.
* **It cuts me off mid-sentence:** raise `VAD_END_SILENCE_MS` (e.g. 500).
* **Nothing happens when I talk:** check the mic level bar under the video; check the server log for
  `Deepgram ASR connected`; run `python -m scripts.check_providers`.
* **`VLM request failed (400)`:** the model name or `reasoning_effort` isn't supported by your provider;
  run the check script, or set `VLM_REASONING_EFFORT=`.
* **`429` / `RESOURCE_EXHAUSTED`:** free-tier rate limit. Requests are retried twice automatically;
  for benchmarks add `--gap 2`.
* **Silero model missing:** `models/silero_vad.onnx` must exist (it ships with the repo); otherwise the
  server falls back to a cruder energy VAD and logs an error.

## 8. Limitations and next steps

* WebSocket over TCP: head-of-line blocking on bad networks. WebRTC (UDP, built-in jitter buffer and AEC)
  would be the production choice; the transport is isolated in one module to make that swap easy.
* A native speech-to-speech model (e.g. a realtime/live API) can beat a cascade on latency, but it hides the
  stages this project is meant to expose and optimise.
* Semantic end-of-turn detection (a small model that predicts whether the sentence is complete) would allow
  a shorter silence threshold without cutting people off.
