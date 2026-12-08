"""Tiny dependency-free vector store with JSON persistence.

Uses hashed bag-of-words embeddings so the project runs with zero extra setup.
For production, swap `embed()` for a real embedding model (e.g. Voyage, OpenAI,
sentence-transformers) and the store for Chroma / Qdrant / pgvector; keep the
same `upsert / search / delete` interface and nothing else changes.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from threading import Lock

DIM = 1024
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the is are was were be to of and or in on at for with it this that as by from".split())


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
    for tok in tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]:  # unigrams + bigrams
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


class VectorStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._docs: dict[str, dict] = {}
        self._lock = Lock()
        if self.path and self.path.exists():
            self._docs = json.loads(self.path.read_text(encoding="utf-8"))

    def upsert(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        with self._lock:
            self._docs[doc_id] = {"text": text, "metadata": metadata or {}, "vector": embed(text)}
            self._save()

    def delete_where(self, **match) -> None:
        with self._lock:
            self._docs = {k: d for k, d in self._docs.items()
                          if not all(d["metadata"].get(mk) == mv for mk, mv in match.items())}
            self._save()

    def search(self, query: str, k: int = 4, min_score: float = 0.05, **where) -> list[dict]:
        q = embed(query)
        with self._lock:
            scored = []
            for doc_id, d in self._docs.items():
                if any(d["metadata"].get(wk) != wv for wk, wv in where.items()):
                    continue
                score = sum(a * b for a, b in zip(q, d["vector"]))
                if score >= min_score:
                    scored.append({"id": doc_id, "text": d["text"], "metadata": d["metadata"], "score": score})
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]

    def __len__(self) -> int:
        return len(self._docs)

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._docs, ensure_ascii=False), encoding="utf-8")
