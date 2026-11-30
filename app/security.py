"""API-key authentication and in-memory rate limiting for protected routes."""

from __future__ import annotations

import hmac
import threading
import time
from collections import deque

from fastapi import Header, HTTPException, Request, status

from .config import Settings


class RateLimiter:
    """A thread-safe sliding-window limiter keyed by client identity."""

    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0) -> None:
        self.limit = max(0, limit_per_minute)
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def hit(self, key: str) -> tuple[bool, int, float]:
        """Record a request. Returns (allowed, remaining, retry_after_seconds)."""

        if not self.enabled:
            return True, -1, 0.0

        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry_after = max(0.0, self.window - (now - bucket[0]))
                return False, 0, retry_after
            bucket.append(now)
            remaining = self.limit - len(bucket)
            return True, remaining, 0.0

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


def _extract_api_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            return token.strip()
        return authorization.strip()
    return None


class SecurityGuard:
    """FastAPI dependency applying API-key auth and per-client rate limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.limiter = RateLimiter(settings.rate_limit_per_minute)

    def _authenticate(self, provided: str | None) -> None:
        expected = self.settings.api_key
        if not expected:
            return
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    async def __call__(
        self,
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
    ) -> None:
        provided = _extract_api_key(x_api_key, authorization)
        self._authenticate(provided)

        client = request.client.host if request.client else "unknown"
        key = provided or client
        allowed, remaining, retry_after = self.limiter.hit(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please slow down.",
                headers={"Retry-After": str(int(round(retry_after)) or 1)},
            )
        request.state.rate_limit_remaining = remaining
