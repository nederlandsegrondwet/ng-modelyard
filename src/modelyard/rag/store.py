from __future__ import annotations

import os
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from modelyard.exceptions import KnowledgeBaseError, OptionalDependencyError
from modelyard.security.paths import open_private_file, secure_mkdir

__all__ = ["SQLiteVectorStore", "SearchHit", "SourceState", "StoredChunk", "VectorStore"]

_SCHEMA: Final = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS sources (id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, "
    "fingerprint TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, "
    "source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE, "
    "text TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, page INTEGER, "
    "vector BLOB NOT NULL)",
    "CREATE INDEX IF NOT EXISTS chunks_source ON chunks (source_id)",
)
_GET_META: Final = "SELECT value FROM meta WHERE key = ?"
_SET_META: Final = (
    "INSERT INTO meta (key, value) VALUES (?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)
_SOURCES: Final = "SELECT path, fingerprint, size, mtime_ns FROM sources"
_UPSERT_SOURCE: Final = (
    "INSERT INTO sources (path, fingerprint, size, mtime_ns) VALUES (?, ?, ?, ?) "
    "ON CONFLICT(path) DO UPDATE SET fingerprint = excluded.fingerprint, size = excluded.size, "
    "mtime_ns = excluded.mtime_ns RETURNING id"
)
_UPDATE_STATE: Final = "UPDATE sources SET fingerprint = ?, size = ?, mtime_ns = ? WHERE path = ?"
_DELETE_CHUNKS: Final = "DELETE FROM chunks WHERE source_id = ?"
_INSERT_CHUNK: Final = (
    "INSERT INTO chunks (source_id, text, start_line, end_line, page, vector) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)
_DELETE_SOURCE: Final = "DELETE FROM sources WHERE path = ?"
_ALL_VECTORS: Final = "SELECT id, vector FROM chunks ORDER BY id"
_CHUNK_BY_ID: Final = (
    "SELECT sources.path, chunks.text, chunks.start_line, chunks.end_line, chunks.page "
    "FROM chunks JOIN sources ON sources.id = chunks.source_id WHERE chunks.id = ?"
)
_COUNT: Final = "SELECT COUNT(*) FROM chunks"
_CLEAR: Final = ("DELETE FROM chunks", "DELETE FROM sources", "DELETE FROM meta")


@dataclass(frozen=True, slots=True)
class SourceState:
    fingerprint: str
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class StoredChunk:
    text: str
    start_line: int
    end_line: int
    page: int | None
    vector: Sequence[float]


@dataclass(frozen=True, slots=True)
class SearchHit:
    path: str
    text: str
    start_line: int
    end_line: int
    page: int | None
    score: float


class VectorStore(ABC):
    @abstractmethod
    def get_meta(self, key: str) -> str | None: ...

    @abstractmethod
    def set_meta(self, key: str, value: str) -> None: ...

    @abstractmethod
    def sources(self) -> dict[str, SourceState]: ...

    @abstractmethod
    def replace_source(
        self, path: str, state: SourceState, chunks: Sequence[StoredChunk]
    ) -> None: ...

    @abstractmethod
    def replace_source_state(self, path: str, state: SourceState) -> None: ...

    @abstractmethod
    def delete_source(self, path: str) -> None: ...

    @abstractmethod
    def search(self, vector: Sequence[float], top_k: int) -> list[SearchHit]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...

    def close(self) -> None:
        return None


def _numpy() -> Any:
    try:
        import numpy  # noqa: PLC0415
    except ImportError as error:
        raise OptionalDependencyError("numpy", "rag") from error
    return numpy


class SQLiteVectorStore(VectorStore):
    def __init__(self, path: Path):
        self._np = _numpy()
        self._path = path
        self._lock = threading.RLock()
        self._matrix: tuple[list[int], Any] | None = None
        secure_mkdir(path.parent)
        if not path.exists():
            os.close(open_private_file(path))
        with self._connect() as connection:
            for statement in _SCHEMA:
                connection.execute(statement)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with (
            self._lock,
            closing(sqlite3.connect(self._path, timeout=10.0)) as connection,
            connection,
        ):
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def get_meta(self, key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(_GET_META, (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(_SET_META, (key, value))

    def sources(self) -> dict[str, SourceState]:
        with self._connect() as connection:
            rows = connection.execute(_SOURCES).fetchall()
        return {
            str(path): SourceState(str(fp), int(size), int(mtime)) for path, fp, size, mtime in rows
        }

    def _encode(self, vector: Sequence[float], dimension: int | None) -> bytes:
        array = self._np.asarray(vector, dtype=self._np.float32)
        if array.ndim != 1 or (dimension is not None and array.shape[0] != dimension):
            raise KnowledgeBaseError("Embedding dimension changed; rebuild the index.")
        if not self._np.all(self._np.isfinite(array)):
            raise KnowledgeBaseError("Embedding contains invalid values.")
        return bytes(array.tobytes())

    def replace_source(self, path: str, state: SourceState, chunks: Sequence[StoredChunk]) -> None:
        stored_dimension = self.get_meta("dimension")
        dimension = int(stored_dimension) if stored_dimension else None
        with self._connect() as connection:
            source_id = connection.execute(
                _UPSERT_SOURCE, (path, state.fingerprint, state.size, state.mtime_ns)
            ).fetchone()[0]
            connection.execute(_DELETE_CHUNKS, (source_id,))
            for chunk in chunks:
                blob = self._encode(chunk.vector, dimension)
                dimension = dimension or len(chunk.vector)
                connection.execute(
                    _INSERT_CHUNK,
                    (source_id, chunk.text, chunk.start_line, chunk.end_line, chunk.page, blob),
                )
            if dimension is not None:
                connection.execute(_SET_META, ("dimension", str(dimension)))
            self._matrix = None

    def replace_source_state(self, path: str, state: SourceState) -> None:
        with self._connect() as connection:
            connection.execute(_UPDATE_STATE, (state.fingerprint, state.size, state.mtime_ns, path))

    def delete_source(self, path: str) -> None:
        with self._connect() as connection:
            connection.execute(_DELETE_SOURCE, (path,))
            self._matrix = None

    def _load_matrix(self) -> tuple[list[int], Any]:
        with self._lock:
            if self._matrix is None:
                with self._connect() as connection:
                    rows = connection.execute(_ALL_VECTORS).fetchall()
                ids = [int(row[0]) for row in rows]
                vectors = [self._np.frombuffer(row[1], dtype=self._np.float32) for row in rows]
                matrix = (
                    self._np.vstack(vectors)
                    if vectors
                    else self._np.zeros((0, 0), dtype=self._np.float32)
                )
                self._matrix = (ids, matrix)
            return self._matrix

    def search(self, vector: Sequence[float], top_k: int) -> list[SearchHit]:
        ids, matrix = self._load_matrix()
        if not ids:
            return []
        query = self._np.asarray(vector, dtype=self._np.float32)
        if query.shape[0] != matrix.shape[1]:
            raise KnowledgeBaseError("Query embedding dimension does not match the index.")
        scores = matrix @ query
        count = min(top_k, len(ids))
        best = self._np.argpartition(-scores, count - 1)[:count]
        ranked = sorted(best.tolist(), key=lambda index: float(scores[index]), reverse=True)
        with self._connect() as connection:
            hits = []
            for index in ranked:
                path, text, start, end, page = connection.execute(
                    _CHUNK_BY_ID, (ids[index],)
                ).fetchone()
                hits.append(
                    SearchHit(
                        str(path), str(text), int(start), int(end), page, float(scores[index])
                    )
                )
        return hits

    def count(self) -> int:
        with self._connect() as connection:
            return int(connection.execute(_COUNT).fetchone()[0])

    def clear(self) -> None:
        with self._connect() as connection:
            for statement in _CLEAR:
                connection.execute(statement)
            self._matrix = None
