#!/usr/bin/env bash
# The fastest configuration measured (US server, see README "Results"):
#   Flux turn detection + think while listening + describe ahead + Groq answers.
# Needs DEEPGRAM_API_KEY, VLM_API_KEY (Gemini, writes the descriptions) and GROQ_API_KEY in .env.
cd "$(dirname "$0")/.." || exit 1
export TURN_DETECTOR=flux SPECULATE_ON_INTERIM=true VISION_MODE=describe ANSWER_PROVIDER=groq ANSWER_MODEL=qwen/qwen3.8-27b
exec python -m app "$@"
