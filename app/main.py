"""FastAPI application: routes, SSE streaming and the static chat UI."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import iterate_in_threadpool

from . import __version__
from .chain import ChatbotService
from .config import get_settings
from .metrics import metrics
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResetRequest,
    ResetResponse,
)
from .security import SecurityGuard

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

settings = get_settings()
logging.getLogger().setLevel(settings.log_level.upper())
service = ChatbotService(settings)
guard = SecurityGuard(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(
        "Starting %s v%s (model=%s, rag=%s, auth=%s).",
        settings.app_name,
        __version__,
        settings.model,
        service.rag_ready(),
        bool(settings.api_key),
    )
    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY is not set; chat requests will fail until configured.")
    yield
    logger.info("Shutting down %s.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description="A domain-expert AI chatbot for costumes and fashion.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    metrics.incr("http_requests_total")
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        metrics.incr("http_errors_total")
        logger.exception(
            "Unhandled error on %s %s (rid=%s).",
            request.method,
            request.url.path,
            request_id,
        )
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{elapsed_ms:.1f}"
    metrics.incr(f"http_status_{response.status_code}")
    logger.info(
        "%s %s -> %s (%.1f ms) rid=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s.", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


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
        version=__version__,
        model=settings.model,
        rag_ready=service.rag_ready(),
        enforce_domain=settings.enforce_domain,
        auth_required=bool(settings.api_key),
        rate_limit_per_minute=settings.rate_limit_per_minute,
    )


@app.get("/metrics", dependencies=[Depends(guard)])
async def metrics_endpoint() -> dict:
    snapshot = metrics.snapshot()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": __version__,
        "sessions": len(service.memory.sessions()),
        **snapshot,
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(guard)])
async def chat(payload: ChatRequest) -> ChatResponse:
    metrics.incr("chat_requests_total")
    try:
        result = service.answer(payload.message, payload.session_id)
    except RuntimeError as exc:
        metrics.incr("chat_errors_total")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - provider errors
        metrics.incr("chat_errors_total")
        logger.exception("Chat failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(
        reply=result.reply,
        session_id=payload.session_id,
        sources=result.sources,
    )


@app.post("/chat/stream", dependencies=[Depends(guard)])
async def chat_stream(payload: ChatRequest) -> StreamingResponse:
    metrics.incr("chat_requests_total")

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
                    metrics.incr("chat_errors_total")
                    yield _sse("error", {"error": event.error})
        except Exception as exc:  # pragma: no cover - safety net
            metrics.incr("chat_errors_total")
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


@app.post("/reset", response_model=ResetResponse, dependencies=[Depends(guard)])
async def reset(payload: ResetRequest) -> ResetResponse:
    cleared = service.memory.clear(payload.session_id)
    return ResetResponse(session_id=payload.session_id, cleared=cleared)
