from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelyard.config import RagSettings
from modelyard.exceptions import KnowledgeBaseError
from modelyard.rag.embedder import Embedder
from modelyard.rag.indexer import Indexer, IndexReport
from modelyard.rag.loaders import LoaderRegistry
from modelyard.rag.prompt import build_messages
from modelyard.rag.store import SearchHit, SQLiteVectorStore, VectorStore
from modelyard.security.paths import secure_mkdir
from modelyard.utils.asyncio import run_blocking

__all__ = ["Answer", "AnswerFunction", "KnowledgeBase", "Source", "index_path_for"]

AnswerFunction = Callable[[list[dict[str, Any]]], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class Source:
    path: str
    text: str
    start_line: int
    end_line: int
    page: int | None
    score: float

    @classmethod
    def from_hit(cls, hit: SearchHit) -> Source:
        return cls(hit.path, hit.text, hit.start_line, hit.end_line, hit.page, hit.score)


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    sources: list[Source]


def index_path_for(index_dir: Path, root: Path) -> Path:
    resolved = root.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return index_dir / f"{resolved.name or 'root'}-{digest}" / "index.db"


class KnowledgeBase:
    def __init__(
        self,
        root: Path,
        *,
        embedder: Embedder,
        answer: AnswerFunction,
        settings: RagSettings,
        index_dir: Path,
        store: VectorStore | None = None,
        loaders: LoaderRegistry | None = None,
        executor: Executor | None = None,
    ):
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            raise KnowledgeBaseError(f"{root} is not a directory.")
        if store is None:
            path = index_path_for(index_dir, resolved)
            secure_mkdir(path.parent)
            store = SQLiteVectorStore(path)
        self._store = store
        self._embedder = embedder
        self._answer = answer
        self._settings = settings
        self._executor = executor
        self._indexer = Indexer(
            resolved, store, embedder, settings, loaders=loaders, executor=executor
        )
        self._indexed = False
        self._lock = asyncio.Lock()

    @property
    def root(self) -> Path:
        return self._indexer.root

    async def index(self) -> IndexReport:
        async with self._lock:
            report = await self._indexer.run()
            self._indexed = True
            return report

    async def _ensure_indexed(self) -> None:
        if not self._indexed:
            await self.index()

    async def search(self, query: str, *, top_k: int | None = None) -> list[Source]:
        if not query.strip():
            raise KnowledgeBaseError("The query is empty.")
        await self._ensure_indexed()
        vector = await self._embedder.embed_query(query)
        limit = top_k or self._settings.top_k
        hits = await run_blocking(self._executor, self._store.search, vector, limit)
        return [Source.from_hit(hit) for hit in hits]

    async def ask(self, question: str, *, top_k: int | None = None) -> Answer:
        sources = await self.search(question, top_k=top_k)
        hits = [
            SearchHit(s.path, s.text, s.start_line, s.end_line, s.page, s.score) for s in sources
        ]
        text = await self._answer(build_messages(question, hits))
        return Answer(text, sources)

    async def count(self) -> int:
        return await run_blocking(self._executor, self._store.count)

    def close(self) -> None:
        self._store.close()
