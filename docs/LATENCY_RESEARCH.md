# Latency research: what the literature and industry say, and what this repo does about it

## 1. The target, in human terms
* People leave ~200 ms of silence between turns, across languages
  (Stivers et al., PNAS 2009, https://doi.org/10.1073/pnas.0903616106), yet producing a
  word takes 600 ms+ (Levinson & Torreira 2015, https://pmc.ncbi.nlm.nih.gov/articles/PMC4464110).
  Humans close the gap by **planning the reply while still listening**. Every fast
  voice system copies that idea (here: speculative start, `app/orchestrator.py`).

## 2. Where real systems are today
| source | what was measured | result |
|---|---|---|
| arXiv 2611.19118 (Nov 2026) | Pipecat / LiveKit / OpenAI speech model, timed at the listener's ear | ~2.1–3.1 s to first sound; framework self-reports understated waits by 9–22% |
| AWS talk, AI Engineer World's Fair 2026 | typical cloud-API cascade | 1.1–1.3 s |
| Twilio latency guide (Nov 2025) | "starting benchmark" budget | STT 350 + LLM 375 + TTS 100 ms; mouth-to-ear target ~1.1 s |
| Artificial Analysis speech-to-speech leaderboard | time to first audio | Gemini 4 Live 0.39 s (95% of replies open with a filler); Gemini 3.1 Flash Live (minimal) 0.96 s |
| Qwen3.8-Omni report | adding video to the input | first token ~590 ms → 840–980 ms |

Lesson: **measure at the listener, report p50 and p95**, and say which boundary
you measured. This repo reports both client-clock and server-clock numbers.

## 3. The fixes, ranked, and where they live in this repo
| # | fix | typical saving | evidence | in this repo |
|---|---|---|---|---|
| 1 | run the server next to the AI services | 500–700 ms from India | India↔US backbone RTT ~220–250 ms; "colocate before tuning models" (Daily, Twilio, Artificial Analysis-based roundups) | `docs/DEPLOY.md` |
| 2 | fewer image tokens | ~100–200 ms (estimate) | Gemini 3 images: 1,120 tokens default, 280 at low; VisionZip: 10% of tokens keeps ~95% accuracy, 8× faster prefill | `VLM_MEDIA_RESOLUTION=low`, `VISION_MAX_FRAMES_PER_TURN=2`, keyframe filter |
| 3 | turn detection that understands words | 100–300 ms | Deepgram Flux ~260 ms end-of-turn (p50, defaults); Twilio reports 200–600 ms faster replies, ~30% fewer false interruptions | `TURN_DETECTOR=flux` (`app/flux.py`) |
| 4 | faster vision model, thinking off | 100–400 ms | TTFT spans 0.23–0.9 s across providers at 10k tokens; reasoning effort minimal→high took one Gemini Live model from 0.96 to 2.99 s | `VLM_MODEL`, `VLM_REASONING_EFFORT=minimal`, `scripts/check_providers.py` times candidates |
| 5 | faster, warm TTS | 30–100 ms | independent medians: ElevenLabs Flash ~188 ms, Aura-2 ~186 ms (long tail), Sonic 3.6 ~289 ms; cold connections dominate first-byte time | warm keep-alive HTTP/2 clients + periodic warm-up |
| 6 | start thinking before the turn ends | overlaps the end-of-turn wait | PredGen, SHANKS (56.9% of tool calls done before the user finished), RelayS2S; LiveKit "preemptive generation" on by default | speculative turns (eager pause or Flux `EagerEndOfTurn`) |
| 7 | make a sound sooner | first sound ~0.3 s | a filler made a speech model audible 471 ms sooner (arXiv 2611.19118); fillers improve perceived response time (arXiv 2507.22352) but overuse can seem less intelligent | `ACK_ENABLED=true` (`app/ack.py`), measured separately as `first_sound` |

## 4. What is NOT done yet (honest future work)
* **Gemini Live mode** (speech-to-speech): its Live API takes 16 kHz PCM audio and
  1 fps JPEG frames and returns 24 kHz audio, the same formats this pipeline uses,
  so it would make a clean comparison baseline. It bypasses the VLM+TTS pipeline
  the challenge asks for, so it belongs in the report as a comparison, not as the main system.
* **India-hosted speech** (Sarvam) for users in India.
* **WebRTC transport** (UDP, jitter buffer, built-in echo cancellation) for bad networks.
* **Interruption classification** (correction vs "mm-hm" backchannel vs noise),
  recommended in the AWS talk; today any confirmed speech interrupts.

## 5. Sources
* Stivers et al. 2009, PNAS: https://doi.org/10.1073/pnas.0903616106
* Levinson & Torreira 2015: https://pmc.ncbi.nlm.nih.gov/articles/PMC4464110
* Externally measured Pipecat/LiveKit/GPT-Live comparison: https://arxiv.org/abs/2611.19118
* Twilio, core latency guide: https://www.twilio.com/en-us/blog/developers/best-practices/guide-core-latency-ai-voice-agents
* Daily, "The world's fastest voice bot": https://www.daily.co/blog/the-worlds-fastest-voice-bot/
* TTFT benchmark roundup (Aug 2026): https://www.marktechpost.com/2026/08/30/lowest-latency-inference-apis-for-voice-and-realtime-agents-a-time-to-first-token-ttft-first-benchmark/
* Deepgram Flux docs: https://developers.deepgram.com/docs/flux/quickstart , eager end-of-turn: https://developers.deepgram.com/docs/flux/voice-agent-eager-eot
* Artificial Analysis speech-to-speech: https://artificialanalysis.ai/speech-to-speech
* Gemini media resolution: https://ai.google.dev/gemini-api/docs/media-resolution
* VisionZip: https://arxiv.org/abs/2412.04467
* Qwen3.8-Omni: https://arxiv.org/abs/2609.25611 ; Qwen3-Omni: https://arxiv.org/abs/2509.17765
* Moshi (full-duplex, 160 ms theoretical / 200 ms practical): https://arxiv.org/abs/2410.00037
* PredGen: https://arxiv.org/abs/2506.15556 ; RelayS2S: https://arxiv.org/abs/2603.23346 ; SHANKS: https://aclanthology.org/2026.acl-long.404.pdf
* Fillers and perceived latency: https://arxiv.org/abs/2507.22352 , https://arxiv.org/abs/2508.11781
* AWS talk "Designing Voice Agents for Real Conversations": https://www.ai.engineer/talks/hMlLw1LeIK8-designing-voice-agents-real-conversations
* Sarvam speech APIs: https://docs.sarvam.ai
