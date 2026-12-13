# Architecture

## Components and events

Each box is an independent `asyncio` task created per browser connection (`app/session.py`).
Components never call each other; they publish and subscribe to typed events (`app/events.py`) on a
per-session `EventBus` (`app/bus.py`). `publish()` is synchronous and non-blocking: every subscriber
has its own queue, so a slow consumer (e.g. the WebSocket writer on a bad network) can never stall
audio ingestion.

```mermaid
flowchart LR
  subgraph Ingestion
    R[transport.reader] -->|AudioFrame| VAD[VADProcessor]
    R -->|AudioFrame| ASR[ASRProcessor]
    R -->|VideoFrame| VIS[VisualBuffer]
    VAD -->|SpeechStarted / Paused / Resumed / Stopped| ASR
  end
  subgraph Inference
    ASR -->|UserTranscript| ORC[Orchestrator]
    VAD -->|speech events| ORC
    VIS -. select_for_turn() .-> ORC
    ORC --> LLM[VLM stream] --> CH[chunker] --> TTS[TTS stream]
  end
  subgraph Rendering
    ORC -->|BotAudio / BotText / Interrupt / TurnCommitted| W[transport.writer] --> B[browser]
  end
  ORC -->|TurnTraceUpdate| M[MetricsRecorder]
  W -->|AudioSent| M
  B -->|client_metrics / playback_*| M
```

The one direct call is `VisualBuffer.select_for_turn()` (a synchronous read of the keyframe buffer),
which avoids a request/response round trip through the bus on the latency-critical path.

## A turn, step by step

```mermaid
sequenceDiagram
  participant U as Browser
  participant V as VAD
  participant A as ASR (Deepgram)
  participant O as Orchestrator
  participant L as VLM
  participant T as TTS
  U->>V: 32 ms audio frames (continuous)
  U->>A: same frames (streamed to Deepgram)
  Note over V: 160 ms of silence
  V->>A: SpeechPaused
  A->>A: send Finalize
  A->>O: UserTranscript
  O->>L: messages + ≤3 keyframes (speculative)
  L-->>O: tokens…
  O->>T: first clause
  T-->>O: PCM (held back, turn not committed)
  Note over V: 320 ms of silence
  V->>O: SpeechStopped → commit
  O->>U: turn_start + buffered PCM, then streaming PCM
  Note over U: user talks over the bot
  V->>O: SpeechStarted (bot busy) → barge-in
  O->>U: interrupt (client flushes worklet queue)
  O->>L: cancel task
  O->>T: cancel task
```

### Turn-taking state machine (VAD, `app/vad.py`)

```
SILENT --(speech ≥ min_speech_ms)--> SPEAKING --(silence ≥ eager)--> PAUSED --(silence ≥ end)--> SILENT
                                        ^                              |
                                        +----(confident speech 64 ms)--+   (SpeechResumed)
```
* Hysteresis: speech starts at p ≥ 0.5 but only ends when p < 0.35, so a word doesn't flicker.
* While the bot is speaking, the start thresholds are stricter (`barge_in_*`) to reject echo and noise.
* `SpeechStarted.onset_t` is the *first* voiced frame, not the confirmation frame, so barge-in
  detection latency can be measured.

### Speculative turns (`app/orchestrator.py`)

| event | uncommitted (speculative) turn | committed turn |
|---|---|---|
| audio produced | buffered in memory | sent to client |
| `SpeechResumed` | discarded silently | n/a |
| `SpeechStopped` | committed: buffer flushed | n/a |
| `SpeechStarted` | discarded | **barge-in** |

### Barge-in (`_barge_in`)

1. Add the turn id to `cancelled_turns`: the writer drops any audio still queued for it (no stale speech).
2. Publish `Interrupt`: the browser posts `flush` to the playback AudioWorklet, silent within one render quantum (~3–5 ms).
3. `task.cancel()`: the httpx streams to the VLM/TTS are closed and generation stops server-side.
4. Conversation history keeps only the part of the reply the user plausibly heard (estimated from playback time).
5. Connections closed by the cancellation are re-warmed in the background.

## Vision pipeline (`app/vision.py`)

Stage 1 (browser): capture at 2–8 fps, downscale to 512 px wide, skip frames whose 16×12 thumbnail
barely changed (1 s heartbeat), and skip video entirely when the socket is congested (audio has priority).

Stage 2 (server), per frame (0.3 ms):
* decode the JPEG at 1/8 scale (`Image.draft`, a DCT-domain downscale);
* features: 8×8 brightness gradients (dHash) + a 16×12 RGB grid;
* `change_score = max(structure, local)`:
  * structure: dHash Hamming distance counting **only bits that are confident in both frames**
    (|gradient| > 3). Plain dHash flips at random on flat surfaces because of sensor noise;
  * local: share of grid cells whose colour changed by > 24 levels after **exposure normalisation**.
    This catches small objects (a global average dilutes them) and ignores lighting changes.
* policy: keep when `change ≥ 0.12` *and* the view is stable (blur-free); during long motion keep one
  frame per second, then the settled view; never more than one keyframe per 250 ms.

Per request: the keyframes from the current utterance window (max 2), plus an on-demand refresh if the
live view changed since the last keyframe, so answers are grounded in what is on screen *now*.
Images are never stored in the conversation history, so the context window stays small.

## Design decisions

| decision | why | trade-off |
|---|---|---|
| WebSocket instead of WebRTC | simple, debuggable, one connection for audio + video + control | TCP head-of-line blocking on lossy networks; browser AEC still applies to the mic |
| Cascade (ASR → VLM → TTS) instead of speech-to-speech | every stage can be measured and optimised, provider-independent | more hops = more round trips |
| HTTP streaming TTS instead of Deepgram's TTS WebSocket | the WebSocket only synthesizes on `Flush`, limited to 20/min; HTTP/2 keep-alive costs the same single round trip and cancels cleanly | one request per chunk |
| Our own VAD for end-of-turn (Deepgram `endpointing=false`) | one source of truth for turn-taking and barge-in; enables speculative start | must be tuned (`VAD_*` settings) |
| Event bus instead of direct calls | decoupled, testable components; easy to add consumers (metrics, UI) | a little indirection |
| Mock providers | whole system testable offline and in CI; reproducible demo without keys | mock answers are not real |
