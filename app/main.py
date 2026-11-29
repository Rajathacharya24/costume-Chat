"""FastAPI application: routes, SSE streaming and the static chat UI."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import iterate_in_threadpool

from . import __version__
from .chain import ChatbotService
from .config import get_settings
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResetRequest,
    ResetResponse,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

settings = get_settings()
service = ChatbotService(settings)

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="A domain-expert AI chatbot for costumes and fashion.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/", include_in_schema=False)
async def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Chat UI not found.")
    return FileResponse(index_file)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        model=settings.model,
        rag_ready=service.rag_ready(),
        enforce_domain=settings.enforce_domain,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    try:
        result = service.answer(payload.message, payload.session_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - provider errors
        logger.exception("Chat failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(
        reply=result.reply,
        session_id=payload.session_id,
        sources=result.sources,
    )


@app.post("/chat/stream")
async def chat_stream(payload: ChatRequest) -> StreamingResponse:
    async def event_generator():
        try:
            async for event in iterate_in_threadpool(
                service.stream(payload.message, payload.session_id)
            ):
                if event.type == "sources":
                    yield _sse("sources", {"sources": event.sources})
                elif event.type == "token":
                    yield _sse("token", {"text": event.text})
                elif event.type == "done":
                    yield _sse(
                        "done",
                        {"reply": event.reply, "sources": event.sources},
                    )
                elif event.type == "error":
                    yield _sse("error", {"error": event.error})
        except Exception as exc:  # pragma: no cover - safety net
            logger.exception("Streaming route failed.")
            yield _sse("error", {"error": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/reset", response_model=ResetResponse)
async def reset(payload: ResetRequest) -> ResetResponse:
    cleared = service.memory.clear(payload.session_id)
    return ResetResponse(session_id=payload.session_id, cleared=cleared)
