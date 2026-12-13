# Demo video script (3–5 minutes)

Record with Xbox Game Bar (Win + Alt + R) or OBS. Headphones on, quiet room,
browser at 100% zoom, the latency panel visible. Do one rehearsal first.

| time | show | say (roughly) |
|---|---|---|
| 0:00–0:20 | README diagram | "A real-time voice assistant that sees through the webcam and answers by voice. Everything streams; the goal is the first audio under 500 ms after you stop talking." |
| 0:20–0:40 | terminal: `python -m app`, then the browser, press Start | "One WebSocket carries 32 ms audio frames and filtered webcam frames up, and streamed speech down." |
| 0:40–1:20 | hold up a coloured object: "What colour is this?" Then a number written on paper | Point at the big latency number and the waterfall: "Each bar is one stage. The model started answering during my pause, before the turn was confirmed: speculative start." |
| 1:20–1:50 | change the scene (swap objects) and ask "What do you see now?" | "Frames are kept only when the scene really changes: the vision panel shows frames received vs. keyframes kept. The model gets at most 2 low-resolution images." |
| 1:50–2:30 | ask a long question ("Tell me a story about…"), interrupt mid-sentence: "Stop, what time is it?" | "Barge-in: the voice detector keeps listening while the bot talks. Generation is cancelled and the playback queue flushed. The panel shows detect → stopped in milliseconds." |
| 2:30–3:10 | terminal: `python -m bench.run_latency_bench --runs 30 --barge-in 10` output, then the chart | "30 runs, p50 and p95, measured on the client clock: user stops speaking → first audio." |
| 3:10–3:50 | `bench/results/ablation_*.md` table | "What each fix is worth, one change at a time: speculative start, low-res images, Flux turn detection, the acknowledgment (reported separately)." |
| 3:50–4:20 | `bench/results/frame_filter.png` | "Compute saved vs. information retained: 5 images per minute instead of 300, every scene change caught within 0.2 s." |
| 4:20–4:40 | `docker compose up` + `pytest` (23 passed) | "Containerized, reproducible, tested offline with mock providers." |

Tips
* Say the numbers out loud and say *where* the server ran (laptop in India or a cloud region).
* If you enable `ACK_ENABLED`, say so: "first sound" vs. "first word of the answer" are different numbers.
* Keep one take with a wrong answer if it happens and explain why (honesty scores better than a perfect take).
