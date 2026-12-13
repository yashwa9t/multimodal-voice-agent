# Frame filter evaluation (Phase 2)

Source: synthetic 90s scenario, 5 fps, 450 frames, 5 semantic changes + 3 distractors (shake, lighting, person walking by). Feature extraction: **0.28 ms/frame** (1/8-scale JPEG decode + dHash + colour thumbnail).

| policy | kept | kept_per_min | recall | recall_1s | mean_delay_s | max_delay_s | freshness_pct | redundant |
|---|---|---|---|---|---|---|---|---|
| all frames (5 fps) | 450 | 300.0 | 6/6 | 6/6 | 0.0 | 0.0 | 100.0 | 405 |
| uniform every 1s | 90 | 60.0 | 6/6 | 6/6 | 0.13 | 0.8 | 99.0 | 75 |
| uniform every 2s | 45 | 30.0 | 6/6 | 6/6 | 0.8 | 1.0 | 94.2 | 32 |
| uniform every 5s | 18 | 12.0 | 6/6 | 2/6 | 2.8 | 4.0 | 79.6 | 7 |
| adaptive thr=0.08 | 8 | 5.3 | 6/6 | 6/6 | 0.1 | 0.2 | 99.3 | 1 |
| adaptive thr=0.12 | 8 | 5.3 | 6/6 | 6/6 | 0.1 | 0.2 | 99.3 | 1 |
| adaptive thr=0.15 | 7 | 4.7 | 6/6 | 5/6 | 2.0 | 11.6 | 88.6 | 0 |
| adaptive thr=0.2 | 7 | 4.7 | 6/6 | 5/6 | 2.03 | 11.6 | 88.3 | 0 |
| adaptive thr=0.3 | 7 | 4.7 | 6/6 | 5/6 | 2.03 | 11.6 | 88.3 | 0 |

recall = semantic scene changes captured at all; recall_1s = captured within 1 s of settling; freshness = % of time the newest keyframe shows the current scene; redundant = keyframes with no new semantic content (caused by distractors). Per turn the model receives at most 2 keyframes (VISION_MAX_FRAMES_PER_TURN) instead of every frame in the utterance window (~20 frames for a 4 s question at 5 fps).
