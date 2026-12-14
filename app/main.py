"""FastAPI entry point: serves the browser client and the /ws endpoint."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .ack import AckLibrary
from .config import Settings, config_warnings, get_settings
from .llm import make_answer_llm, make_llm
from .metrics import REGISTRY
from .session import Session
from .tts import make_tts

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
KEEP_WARM_S = 3.0  # measured: Deepgram drops idle connections after 3-8 s (scripts/diagnose.py)

log = logging.getLogger("app")


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    logging.basicConfig(level=s.log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        for warning in config_warnings(s):
            log.warning("config: %s", warning)
        # LLM and TTS clients are shared by all sessions so their connections stay warm.
        app.state.llm = make_llm(s)
        app.state.tts = make_tts(s)
        app.state.answer_llm = make_answer_llm(s)  # describe mode: optional fast text model
        await asyncio.gather(app.state.llm.warmup(), app.state.tts.warmup(),
                             *([app.state.answer_llm.warmup()] if app.state.answer_llm else []))
        app.state.ack = None
        if s.ack_enabled:  # optional instant acknowledgment clips, synthesized once (app/ack.py)
            app.state.ack = AckLibrary(s, app.state.tts)
            try:
                await asyncio.wait_for(app.state.ack.prepare(), 20)
            except Exception as e:
                log.warning("acknowledgment clips unavailable: %s", e)
        warm = asyncio.create_task(_keep_warm(app))
        log.info("ready: open http://localhost:%s", s.port)
        try:
            yield
        finally:
            warm.cancel()
            await app.state.llm.close()
            await app.state.tts.close()
            if app.state.answer_llm is not None:
                await app.state.answer_llm.close()

    app = FastAPI(title="Real-time multimodal voice agent", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "providers": {"asr": s.asr_provider, "vlm": s.vlm_provider, "vlm_model": s.vlm_model, "tts": s.tts_provider,
                          "vad": s.vad_provider, "vision_mode": s.vision_mode, "answer": f"{s.answer_provider}:{s.answer_model}"},
        }

    @app.get("/api/metrics")
    async def metrics():
        return JSONResponse(REGISTRY.summary())

    @app.post("/api/metrics/reset")
    async def metrics_reset():
        REGISTRY.reset()
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        st = ws.app.state
        await Session(ws, s, st.llm, st.tts, getattr(st, "ack", None), getattr(st, "answer_llm", None)).run()

    return app


async def _keep_warm(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(KEEP_WARM_S)
        clients = [app.state.llm, app.state.tts] + ([app.state.answer_llm] if app.state.answer_llm else [])
        await asyncio.gather(*(c.warmup() for c in clients), return_exceptions=True)


app = create_app()
