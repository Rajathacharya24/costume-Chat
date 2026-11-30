"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    sources: list[str] = Field(default_factory=list)


class ResetRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)


class ResetResponse(BaseModel):
    session_id: str
    cleared: bool


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    model: str
    rag_ready: bool
    enforce_domain: bool
    auth_required: bool
    rate_limit_per_minute: int
