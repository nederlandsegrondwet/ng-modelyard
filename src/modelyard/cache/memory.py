from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from modelyard.cache.base import ResponseCache

__all__ = ["MemoryCache"]


class MemoryCache(ResponseCache):
    def __init__(
        self,
        *,
        max_entries: int,
        ttl_seconds: float,
        max_entry_bytes: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(max_entry_bytes=max_entry_bytes)
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
        self._lock = threading.Lock()

    async def _get(self, key: str) -> bytes | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= self._clock():
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    async def _set(self, key: str, value: bytes) -> None:
        with self._lock:
            self._entries[key] = (self._clock() + self._ttl, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    async def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    async def size(self) -> int:
        with self._lock:
            return len(self._entries)
