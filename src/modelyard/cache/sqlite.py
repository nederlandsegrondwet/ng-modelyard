from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Executor
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Final

from modelyard.cache.base import ResponseCache
from modelyard.security.paths import open_private_file, secure_mkdir
from modelyard.utils.asyncio import run_blocking

__all__ = ["SQLiteCache"]

_SCHEMA: Final = (
    "CREATE TABLE IF NOT EXISTS responses ("
    "key TEXT PRIMARY KEY, value BLOB NOT NULL, expires_at REAL NOT NULL, "
    "accessed_at REAL NOT NULL)"
)
_INDEX: Final = "CREATE INDEX IF NOT EXISTS responses_accessed ON responses (accessed_at)"
_SELECT: Final = "SELECT value, expires_at FROM responses WHERE key = ?"
_TOUCH: Final = "UPDATE responses SET accessed_at = ? WHERE key = ?"
_DELETE: Final = "DELETE FROM responses WHERE key = ?"
_UPSERT: Final = (
    "INSERT INTO responses (key, value, expires_at, accessed_at) VALUES (?, ?, ?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value, expires_at = excluded.expires_at, "
    "accessed_at = excluded.accessed_at"
)
_PURGE_EXPIRED: Final = "DELETE FROM responses WHERE expires_at <= ?"
_TRIM: Final = (
    "DELETE FROM responses WHERE key IN "
    "(SELECT key FROM responses ORDER BY accessed_at ASC "
    "LIMIT max(0, (SELECT COUNT(*) FROM responses) - ?))"
)
_COUNT: Final = "SELECT COUNT(*) FROM responses"
_CLEAR: Final = "DELETE FROM responses"


class SQLiteCache(ResponseCache):
    def __init__(
        self,
        path: Path,
        *,
        max_entries: int,
        ttl_seconds: float,
        max_entry_bytes: int,
        executor: Executor | None = None,
        clock: Callable[[], float] = time.time,
    ):
        super().__init__(max_entry_bytes=max_entry_bytes)
        self._path = path
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._executor = executor
        self._clock = clock
        self._lock = threading.Lock()
        secure_mkdir(path.parent)
        if not path.exists():
            os.close(open_private_file(path))
        with self._connect() as connection:
            connection.execute(_SCHEMA)
            connection.execute(_INDEX)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with (
            self._lock,
            closing(sqlite3.connect(self._path, timeout=5.0)) as connection,
            connection,
        ):
            yield connection

    def _get_sync(self, key: str) -> bytes | None:
        now = self._clock()
        with self._connect() as connection:
            row = connection.execute(_SELECT, (key,)).fetchone()
            if row is None:
                return None
            value, expires_at = row
            if expires_at <= now:
                connection.execute(_DELETE, (key,))
                return None
            connection.execute(_TOUCH, (now, key))
        return bytes(value)

    def _set_sync(self, key: str, value: bytes) -> None:
        now = self._clock()
        with self._connect() as connection:
            connection.execute(_UPSERT, (key, value, now + self._ttl, now))
            connection.execute(_PURGE_EXPIRED, (now,))
            connection.execute(_TRIM, (self._max_entries,))

    def _clear_sync(self) -> None:
        with self._connect() as connection:
            connection.execute(_CLEAR)

    def _size_sync(self) -> int:
        with self._connect() as connection:
            return int(connection.execute(_COUNT).fetchone()[0])

    async def _get(self, key: str) -> bytes | None:
        return await run_blocking(self._executor, self._get_sync, key)

    async def _set(self, key: str, value: bytes) -> None:
        await run_blocking(self._executor, self._set_sync, key, value)

    async def clear(self) -> None:
        await run_blocking(self._executor, self._clear_sync)

    async def size(self) -> int:
        return await run_blocking(self._executor, self._size_sync)
