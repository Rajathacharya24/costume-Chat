"""Thread-safe, in-memory per-session conversation history."""

from __future__ import annotations

import threading
from typing import Literal

Role = Literal["user", "assistant", "system"]
Message = dict[str, str]


class SessionMemory:
    """Keep the last N messages for each session.

    History is intentionally process-local: it is simple, fast and good
    enough for anonymous sessions. Swap in Redis or a database if the app
    is scaled horizontally.
    """

    def __init__(self, max_messages: int = 20) -> None:
        self.max_messages = max(0, max_messages)
        self._store: dict[str, list[Message]] = {}
        self._lock = threading.Lock()

    def history(self, session_id: str) -> list[Message]:
        """Return a copy of the session history."""

        with self._lock:
            return [dict(message) for message in self._store.get(session_id, [])]

    def add(self, session_id: str, role: Role, content: str) -> None:
        """Append a message and trim the session to ``max_messages``."""

        with self._lock:
            messages = self._store.setdefault(session_id, [])
            messages.append({"role": role, "content": content})
            if self.max_messages and len(messages) > self.max_messages:
                del messages[: len(messages) - self.max_messages]

    def clear(self, session_id: str) -> bool:
        """Drop a session's history. Returns True if anything was removed."""

        with self._lock:
            return self._store.pop(session_id, None) is not None

    def sessions(self) -> list[str]:
        with self._lock:
            return list(self._store)
