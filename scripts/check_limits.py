"""How much of the Groq free tier is left? (the fast answer model in describe mode)

Sends ONE tiny request and prints Groq's rate-limit headers in plain words. Free tier for
qwen/qwen3.8-27b (console.groq.com/docs/rate-limits): 10 requests/minute, 100 requests/day,
8K tokens/minute, 200K tokens/day. A full benchmark (12 easy + 16 hard questions) needs
roughly 30-45 requests, because replies started early that turn out wrong also count.

    python -m scripts.check_limits                  # uses GROQ_API_KEY from .env / environment
    python -m scripts.check_limits --model openai/gpt-oss-20b
"""
from __future__ import annotations

import argparse

import httpx

from app.config import get_settings
from app.llm import GROQ_ANSWER_DEFAULT, groq_settings, groq_reasoning_effort


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    args = ap.parse_args()
    s = get_settings()
    g = groq_settings(s)
    if not g.vlm_api_key:
        print("No Groq key: set GROQ_API_KEY (starts with gsk_) in .env or in the environment.")
        return
    model = args.model or s.answer_model or GROQ_ANSWER_DEFAULT
    body = {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 5}
    if groq_reasoning_effort(model):
        body["reasoning_effort"] = groq_reasoning_effort(model)
    r = httpx.post(g.vlm_base_url.rstrip("/") + "/chat/completions", json=body, timeout=20,
                   headers={"Authorization": f"Bearer {g.vlm_api_key}"})
    h = {k.lower(): v for k, v in r.headers.items()}
    print(f"model {model}: HTTP {r.status_code} ({'OK' if r.status_code == 200 else 'refused'})")
    if "x-ratelimit-limit-requests" in h:
        print(f"  requests left today:        {h.get('x-ratelimit-remaining-requests')} of {h.get('x-ratelimit-limit-requests')}"
              f"  (back to full in {h.get('x-ratelimit-reset-requests')})")
    if "x-ratelimit-limit-tokens" in h:
        print(f"  tokens left this minute:    {h.get('x-ratelimit-remaining-tokens')} of {h.get('x-ratelimit-limit-tokens')}"
              f"  (back to full in {h.get('x-ratelimit-reset-tokens')})")
    if "retry-after" in h:
        print(f"  Groq asks to wait:          {h['retry-after']} s")
    if r.status_code != 200:
        msg = r.text
        try:
            msg = r.json().get("error", {}).get("message", r.text)
        except ValueError:
            pass
        print("  message:", " ".join(msg.split())[:300])


if __name__ == "__main__":
    main()
