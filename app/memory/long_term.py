"""Long-term memory: durable facts about each user, retrieved by relevance."""
from __future__ import annotations

import hashlib

from app.memory.vector_store import VectorStore


class LongTermMemory:
    def __init__(self, store: VectorStore):
        self.store = store

    def save(self, user_id: str, fact: str) -> None:
        doc_id = "mem_" + hashlib.sha1(f"{user_id}:{fact}".encode()).hexdigest()[:16]
        self.store.upsert(doc_id, fact, {"user_id": user_id})

    def recall(self, user_id: str, query: str, k: int = 3) -> list[str]:
        return [h["text"] for h in self.store.search(query, k=k, min_score=0.1, user_id=user_id)]

    def forget_user(self, user_id: str) -> None:
        self.store.delete_where(user_id=user_id)
