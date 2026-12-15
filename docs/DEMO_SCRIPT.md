# Demo video script (about 4–5 minutes)

Record the screen with Xbox Game Bar (Win + Alt + R) or OBS. Headphones on, quiet room, browser at
100% zoom, the latency panel visible. **Never show `.env` or paste a key on screen**: start the server
with the `read -s` command below, which hides the key.

Quota: Groq's free tier allows 10 requests/minute and 100/day. One take needs about 15. Check what is
left first with `python -m scripts.check_limits`, and rehearse in mock mode (no keys, no quota):
`ASR_PROVIDER=mock VLM_PROVIDER=mock TTS_PROVIDER=mock VAD_PROVIDER=energy python -m app`.

## Before recording (in the codespace)

```
read -s -p "Groq key: " G; echo; GROQ_API_KEY=$G bash scripts/run_fast.sh
```
Open the forwarded port 8000 in Chrome (Ports tab → globe icon), allow camera and microphone.

## Script

| time | show | say (roughly) |
|---|---|---|
| 0:00–0:25 | README top (diagram) | "A real-time voice assistant that sees through the webcam and answers by voice. Everything streams; the goal is the first audio of the answer under 500 ms after I stop talking." |
| 0:25–0:50 | Report Figure 1 (`docs/REPORT.pdf`, page 2) | "The key idea: the picture is understood while I'm still talking. Every new camera frame is described in the background, so when my question ends a fast text model only has to read about 70 words." |
| 0:50–1:40 | Browser: hold up a coloured object, "What colour is this?". Then a number on paper, "What number is this?" | Point at the latency number and waterfall: "My laptop is in India and the server runs on a US cloud machine next to the AI services, so these numbers include about 250 ms of network round trip. Measured on the server machine, the answer starts in about 270 ms (median of 56 questions)." |
| 1:40–2:10 | Swap the object, ask right away: "What do you see now?" | "A new keyframe is kept only when the scene really changes. If the view changes while I'm still asking, the reply is restarted with the new view, so it never describes the old one." |
| 2:10–2:50 | Ask: "Tell me a long story about this object." Interrupt mid-sentence: "Stop. What colour is it?" | "Barge-in: the voice detector keeps listening while the bot talks. Generation and speech are cancelled in about one millisecond, and the browser flushes its audio." |
| 2:50–3:40 | Terminal: `cat bench/results/final_run2_hard.txt` (summary part), then Report Figure 3 | "The benchmark: spoken questions streamed in real time, 56 questions over two runs. Median 266 ms, 51 of 56 under 500 ms, 52 of 56 correct, including small text, counting, partly hidden objects, dim light and follow-up memory questions. The 4 misses are one speech-recognition error: the synthetic voice's 'shape' was heard as 'shake'. One question took 1.6 s because the free Groq tier rate-limited it; the system then answers from the picture at once instead of waiting." |
| 3:40–4:10 | Report Section 5.3 table | "How I got here: answering from the picture took 941 ms because the vision model needs about 720 ms for its first word. Moving the picture work off the critical path and answering with a text model that starts in about 85 ms brought it to about 270." |
| 4:10–4:30 | `bench/results/frame_filter.md` or `.png` | "Frame filtering: 8 of 450 frames kept, every scene change caught within 0.2 s." |
| 4:30–4:50 | Terminal: `python -m pytest -q` (70 passed) | "70 automated tests, CI on every push builds and benchmarks the Docker image, and a mock mode runs everything offline." |

## Tips

* Say *where* the server runs and that the live numbers include your network; the benchmark numbers don't.
* If an answer is wrong or slow, keep the take and say why (honesty scores better than a perfect take).
* Upload to YouTube as **Unlisted** and put the link into the report and the submission text.
