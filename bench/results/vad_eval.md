# Voice activity detection evaluation (Phase 1)

Speech: espeak-ng synthetic voice (8 questions); track 42 s with 8 questions (3 with a 200 ms pause inside) and 8 non-speech distractors (keyboard, knock, noise burst, music chord). Same `VADProcessor` as the server, 32 ms frames, settings: start 0.5, stop 0.35, min speech 96 ms, pause 160 ms, end 320 ms.

| vad | noise | precision | recall | f1 | turns_found | false_starts | cut_offs | onset_ms | pause_ms | end_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| silero | clean | 0.834 | 0.982 | 0.902 | 8/8 | 2 | 0 | 99 | 187 | 347 |
| silero | 20 dB SNR | 0.832 | 0.989 | 0.904 | 8/8 | 2 | 0 | 100 | 194 | 354 |
| silero | 10 dB SNR | 0.85 | 0.982 | 0.911 | 8/8 | 2 | 0 | 123 | 236 | 396 |
| silero | 5 dB SNR | 0.842 | 0.98 | 0.906 | 8/8 | 2 | 0 | 123 | 234 | 394 |
| energy (baseline) | clean | 0.759 | 0.947 | 0.843 | 8/8 | 6 | 0 | 93 | 154 | 314 |
| energy (baseline) | 20 dB SNR | 0.756 | 0.964 | 0.848 | 8/8 | 6 | 0 | 93 | 154 | 314 |
| energy (baseline) | 10 dB SNR | 0.342 | 1.0 | 0.51 | 0/8 | 0 | 0 | None | None | None |
| energy (baseline) | 5 dB SNR | 0.341 | 1.0 | 0.508 | 0/8 | 0 | 0 | None | None | None |

False barge-ins while the bot is speaking (distractor-only track, stricter barge-in settings: threshold 0.6, min 128 ms):

* silero: 0.0 per minute
* energy (baseline): 15.7 per minute

precision/recall/F1 = per 32 ms frame, model decision vs. true speech frames; turns_found = questions that triggered SpeechStarted; false_starts = SpeechStarted during a distractor; cut_offs = turn ended inside a question's internal 200 ms pause; onset/pause/end = median ms from true speech start/end to SpeechStarted / SpeechPaused (speculative start) / SpeechStopped (turn committed).

Known weakness: sustained musical tones can look like voiced speech to Silero (see false_starts). Two later layers stop that from becoming a reply: speech-to-text returns no words for music, and the orchestrator ignores turns with an empty transcript; while the bot talks, the stricter barge-in settings apply.
