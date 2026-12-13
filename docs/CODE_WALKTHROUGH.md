# Code walkthrough (read in this order)

This is a guided tour for understanding and explaining the project. Each step names the file, what
to look at, and the question an interviewer is likely to ask about it.

## 1. `app/events.py` + `app/bus.py`: the backbone
Every piece of data that moves through the system is a small dataclass event. `EventBus.publish()`
puts the event into the queue of every subscriber that asked for that type.
* **Q: Why a bus instead of calling functions directly?** Decoupling. The VAD doesn't know the ASR
  exists. You can add a new consumer (e.g. a logger) without touching anything else. And because
  each subscriber has its own queue, a slow one can't block a fast one.

## 2. `app/transport.py`: the only code that talks to the browser
Reader: parses binary frames (`[kind][seq][payload]`) into `AudioFrame` / `VideoFrame`.
Writer: one task that sends everything, in order. It drops audio for cancelled turns.
* **Q: Why send a sequence number with each audio frame?** So the server can tell the browser
  "the user stopped speaking at frame #N", and the browser can compute true end-to-end latency
  on its own clock (two different machines' clocks can't be compared directly).

## 3. `web/capture-worklet.js` and `web/playback-worklet.js`
AudioWorklets run on the browser's real-time audio thread. Capture: resample 48 kHz → 16 kHz,
send 512-sample frames (32 ms). Playback: a queue of PCM chunks played back to back; `flush`
empties it instantly (barge-in).
* **Q: Why not just use an `<audio>` element?** It can't play a stream of tiny raw PCM chunks
  gaplessly, and it can't be silenced within milliseconds.

## 4. `app/vad.py`: who is talking?
`SileroVAD` gives a speech probability per 32 ms. `VADProcessor.step()` is a state machine that turns
those probabilities into SpeechStarted / Paused / Resumed / Stopped.
* **Q: Why two silence thresholds?** At 160 ms we *guess* the user is done and start generating;
  at 320 ms we're *sure* and release the audio. The guess saves time; holding the audio prevents
  talking over someone who was only pausing.
* **Q: What is hysteresis?** Different thresholds to enter (0.5) and leave (0.35) the speaking state,
  so borderline frames don't make it flicker on and off.

## 5. `app/asr/deepgram.py`: speech to text while you speak
Audio streams continuously to Deepgram. On a pause we send `Finalize`, which forces final results
for everything buffered, then return the accumulated transcript.

## 6. `app/vision.py`: what to show the model
Read the module docstring first, then `change_score()` and `KeyframeSelector.decide()`.
* **Q: Why not send every frame?** 30 fps × 280–1,120 tokens per image (Gemini 3) would blow up the context window,
  latency and cost, and consecutive frames carry almost no new information.
* **Q: How do you know your filter doesn't lose information?** `bench/eval_frame_filter.py`: ground-truth
  scenario; it measures recall, capture delay and freshness against uniform sampling baselines.

## 7. `app/orchestrator.py`: the brain
Start with the module docstring and `handle()`. Then `_start_turn` → `_run_turn` (VLM stream →
chunker → TTS stream, as two concurrent tasks connected by a queue) → `_commit` → `_emit_audio`.
Then `_barge_in`.
* **Q: How do you cancel within 150 ms?** The LLM and TTS calls run inside one asyncio task;
  `task.cancel()` raises `CancelledError` inside the `async for` loops, which closes the HTTP streams.
  The transport drops queued audio, and the browser flushes its playback queue. Measured: well under 150 ms.

## 8. `app/chunker.py`: when to start speaking
TTS needs complete phrases to sound natural, but waiting for a full sentence costs latency.
First chunk: first clause (≥ 3 words) or 10 words. Later: whole sentences.

## 9. `app/metrics.py` + `bench/`: proving it
Timestamps from three sources (orchestrator, transport, browser) merged per turn. The benchmark client
(`bench/client.py`) is a scripted browser that streams real-time mic audio and webcam frames.

## Terms
* **TTFAB**: time to first audio byte. **TTFT**: time to first token.
* **p50 / p95**: median / 95th percentile: "95% of turns were faster than this".
* **VAD**: voice activity detection. **AEC**: acoustic echo cancellation.
* **Speculative execution**: starting work before you're sure it's needed, discarding it if not.

## 10. The latency features (`app/flux.py`, `app/ack.py`, `bench/run_ablation.py`)
* **Q: Why did you add Deepgram Flux when you already had a VAD?** A silence timer can't tell
  "I'm done." from "I'm... thinking". Flux decides end-of-turn from the words and the audio, and hands
  over the final transcript with the event, which removes the separate finalize round trip. The local VAD
  still runs in "shadow mode" for exact timing and instant barge-in.
* **Q: Isn't the "Hmm." acknowledgment cheating the metric?** It would be if reported as TTFAB. It's
  off by default, and when on it is measured separately (`first_sound` vs `ttfab`). Research shows
  fillers make waits feel shorter, and production speech models use them heavily, but overuse can make
  an agent seem less intelligent.
* **Q: Why low media resolution?** On Gemini 3 a picture costs 1,120 tokens by default and 280 at low.
  Prefill time grows with input tokens, so fewer image tokens means an earlier first token. The keyframe
  filter already picked the *right* frames, so we can afford fewer, smaller ones.
* **Q: How do you know each fix helps?** `bench/run_ablation.py` switches them on one at a time, on the
  same questions, and reports p50/p95 per configuration.
* **Q: What's the biggest remaining latency?** Distance. Each round trip India↔US is ~220–250 ms and a
  cascade makes about three per reply. `scripts/check_providers.py` measures it and predicts TTFAB.
