"""Knowledge base (RAG): ingest documents, chunk them, search them."""
from __future__ import annotations

from pathlib import Path

from app.memory.vector_store import VectorStore


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


class KnowledgeBase:
    def __init__(self, store: VectorStore):
        self.store = store

    def add_document(self, source: str, text: str) -> int:
        self.store.delete_where(source=source)  # re-ingest replaces old chunks
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            self.store.upsert(f"{source}#{i}", chunk, {"source": source, "chunk": i})
        return len(chunks)

    def ingest_directory(self, path: str | Path, patterns=("*.md", "*.txt")) -> int:
        root = Path(path)
        if not root.exists():
            return 0
        total = 0
        for pattern in patterns:
            for f in sorted(root.rglob(pattern)):
                total += self.add_document(str(f.relative_to(root)), f.read_text(encoding="utf-8"))
        return total

    def search(self, query: str, k: int = 4) -> list[dict]:
        return self.store.search(query, k=k)
