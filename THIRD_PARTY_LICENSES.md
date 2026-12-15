# Third-party code, models and services

All code in `app/`, `web/`, `bench/`, `scripts/` and `tests/` was written for this challenge.
Third-party code is used only as unmodified libraries installed from PyPI (`requirements.txt`),
plus one bundled model file. Nothing is copied into the source tree.

## Python libraries (`requirements.txt`)

| Library | Used for | License | Link |
|---|---|---|---|
| fastapi | web server, WebSocket endpoint | MIT | https://github.com/fastapi/fastapi |
| uvicorn[standard] | ASGI server | BSD-3-Clause | https://github.com/encode/uvicorn |
| websockets | WebSocket client (Deepgram streaming) | BSD-3-Clause | https://github.com/python-websockets/websockets |
| httpx[http2] (with h2) | HTTP/2 client for the AI services | BSD-3-Clause (h2: MIT) | https://github.com/encode/httpx |
| numpy | audio and image arrays | BSD-3-Clause | https://github.com/numpy/numpy |
| pillow | JPEG decode/encode, auto-exposure | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| onnxruntime | runs the Silero VAD model | MIT | https://github.com/microsoft/onnxruntime |
| pydantic-settings | configuration | MIT | https://github.com/pydantic/pydantic-settings |
| matplotlib | benchmark charts only | Matplotlib License (BSD-style, PSF-based) | https://matplotlib.org/stable/project/license.html |
| pytest | tests only | MIT | https://github.com/pytest-dev/pytest |
| espeakng-loader | **benchmark only**: synthesizes test speech for `bench/eval_vad.py` | bundles eSpeak NG, **GPL-3.0** | https://github.com/thewh1teagle/espeakng-loader, https://github.com/espeak-ng/espeak-ng |

**About eSpeak NG (GPL-3.0):** it is used only to create test audio when running the VAD
benchmark. It is loaded at benchmark time through `ctypes`, it is not imported by the
application (`app/`), and the server runs without it (`pip uninstall espeakng-loader` changes
nothing in the app). It can be dropped if the license is not acceptable; only the offline VAD
benchmark would then need another source of test speech.

Transitive dependencies (installed automatically by the libraries above) can be listed with
`pip install pip-licenses && pip-licenses`.

## Bundled model

| File | What | License |
|---|---|---|
| `models/silero_vad.onnx` | Silero VAD v6.3, from the `silero-vad` package | MIT, Copyright (c) 2020-present Silero Team, https://github.com/snakers4/silero-vad |

## Browser

No third-party JavaScript or CSS: `web/` uses only standard browser APIs (WebSocket,
getUserMedia, AudioWorklet).

## Cloud AI services (used through their public APIs, not included as code)

| Service | Used for | Terms |
|---|---|---|
| Deepgram (Flux, Nova-3, Aura-2) | speech-to-text, turn detection, text-to-speech | https://deepgram.com/terms |
| Google Gemini API | scene descriptions, answers from pictures | https://ai.google.dev/gemini-api/terms |
| Groq (Qwen 3.8 27B) | fast text answers | https://groq.com/terms-of-use |

Each user supplies their own API keys in `.env`; no keys are included in the submission.

## AI assistance

Development used an AI coding assistant (Claude) for code generation and analysis, as stated
in the report.
