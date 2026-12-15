"""What happened in each question of the latest session: which path answered (description or
picture), how long each stage took, and which replies were thrown away before they were heard.

    python -m scripts.turn_report            # latest session in metrics/
    python -m scripts.turn_report metrics/session-xxxx.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def ms(r: dict, a: str, b: str) -> str:
    return f"{r[a] - r[b]:.0f}" if r.get(a) is not None and r.get(b) is not None else "-"


def main() -> None:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        files = sorted(Path("metrics").glob("session-*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            print("no metrics/session-*.jsonl yet: run the server and ask something first")
            return
        path = files[-1]
    print(f"{path}\n")
    print(f"{'turn':>4}  {'thrown away?':22s} {'path':38s} {'answer':>6} {'model':>6} {'speech':>6} {'reply ready at':>14}  first phrase")
    for line in path.read_text().splitlines():
        r = json.loads(line)
        path_ = (r.get("vision_path") or "images")[:38]
        print(f"{r.get('turn_id', '?'):>4}  {str(r.get('discarded') or '-')[:22]:22s} {path_:38s} "
              f"{ms(r, 't_audio_sent', 't_last_voiced'):>6} {ms(r, 't_llm_first_token', 't_llm_request'):>6} "
              f"{ms(r, 't_tts_first_audio', 't_first_chunk'):>6} {ms(r, 't_first_chunk', 't_last_voiced'):>14}  "
              f"{(r.get('first_chunk_text') or '')[:40]!r}" + (f"  [retried x{r['llm_retries']}]" if r.get("llm_retries") else ""))
    print("\nanswer = end of speech -> first answer audio sent (ms); model = model's first word; speech = text-to-speech "
          "first audio; reply ready at = first phrase ready, relative to the end of speech (negative = before the user "
          "finished).")


if __name__ == "__main__":
    main()
