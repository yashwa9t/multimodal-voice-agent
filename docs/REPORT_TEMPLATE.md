# Report: Real-Time Multimodal Voice Agent

> Template: replace every _italic placeholder_ with your own numbers and observations.
> Numbers come from `bench/results/*.md` and `GET /api/metrics`.

## 1. Summary
_One paragraph: what you built, the headline TTFAB (p50/p95), barge-in time, frame reduction, accuracy._

## 2. Architecture
* Event-driven, one asyncio task per component, typed event bus (diagram: docs/ARCHITECTURE.md).
* Stack: FastAPI WebSocket server · Silero VAD (ONNX) · Deepgram streaming ASR · _VLM model_ via
  OpenAI-compatible API · Deepgram Aura-2 TTS · AudioWorklet capture/playback in the browser.
* Why a cascade and not speech-to-speech; why WebSocket and not WebRTC (see "Design decisions").

## 3. Phase 1: Streaming ingestion and VAD
* Transport protocol (binary audio/video frames + JSON control), 32 ms frames, sequence numbers.
* VAD: Silero + hysteresis state machine; eager pause vs. end-of-turn thresholds; stricter thresholds during bot speech.
* _Observations: false triggers, tuning you did (values), behaviour with/without headphones._

## 4. Phase 2: Dynamic visual buffering and token optimisation
* Two-stage filter (edge + server), change score definition, stability/motion policy, per-request selection.
* Results table from `bench/results/frame_filter.md` (+ chart), and from your own webcam recording if you made one.
* Tokens per turn: _≤2 images × 280 = 560 (low resolution) vs. ~20 × 1,120 = 22,400 naive at Gemini 3 default_.

## 5. Phase 3: Pipelined streaming inference (VLM + TTS)
* Speculative turn-taking, chunking strategy, warm connections, prompt design.
* Latency results (N = _30_ runs): table from `bench/results/latency_*.md`, chart, waterfall screenshot.
* Stage breakdown: where the time goes (_VAD wait, ASR finalize, VLM TTFT, TTS TTFB, network_).
* Visual-verbal accuracy: _x/y_ overall, per case; failure analysis.
* Ablation table from `python -m bench.run_ablation --runs 12` (`bench/results/ablation_*.md`):
  baseline → + speculative start → + low-res images → + Flux → + acknowledgment. One row per change, p50/p95.
* Say where the server ran (laptop in India / cloud region) and where the client ran. Network distance is
  the largest single factor (see `docs/LATENCY_RESEARCH.md`); don't let it hide in the numbers.
* If the acknowledgment is on, report *first sound* and *answer* TTFAB as two separate numbers.

## 6. Phase 4: Barge-in
* Mechanism (cancel tasks, drop queued audio, flush worklet) and measurement definitions.
* Results: detect → cancelled _p50/p95_, detect → client stopped _p50/p95_, onset → detection.

## 7. Reproducibility
`docker compose up --build` · `python -m pytest -q` · `python -m bench.run_latency_bench --runs 30 --barge-in 10`.

## 8. Limitations and future work
_Network distance to APIs, echo without headphones, semantic end-of-turn detection, WebRTC, local models._
