"""Short-term memory: the recent conversation per session.

In-memory for development. For production replace with Redis (same interface).
"""
from __future__ import annotations

from collections import defaultdict
from threading import Lock


class ConversationStore:
    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self._data: dict[str, list[dict]] = defaultdict(list)
        self._lock = Lock()

    def get(self, session_id: str) -> list[dict]:
        with self._lock:
            return [dict(m) for m in self._data[session_id]]

    def append(self, session_id: str, user_text: str, assistant_text: str) -> None:
        with self._lock:
            msgs = self._data[session_id]
            msgs += [{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]
            overflow = len(msgs) - self.max_turns * 2
            if overflow > 0:
                del msgs[:overflow]  # always an even number -> starts with a user turn

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)
