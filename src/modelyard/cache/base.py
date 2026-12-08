from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

__all__ = ["CacheStats", "ResponseCache"]


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    misses: int
    entries: int


class ResponseCache(ABC):
    def __init__(self, *, max_entry_bytes: int):
        self._max_entry_bytes = max_entry_bytes
        self._hits = 0
        self._misses = 0

    def accepts(self, value: bytes) -> bool:
        return len(value) <= self._max_entry_bytes

    def _count(self, value: bytes | None) -> bytes | None:
        if value is None:
            self._misses += 1
        else:
            self._hits += 1
        return value

    async def get(self, key: str) -> bytes | None:
        return self._count(await self._get(key))

    async def set(self, key: str, value: bytes) -> None:
        if self.accepts(value):
            await self._set(key, value)

    @abstractmethod
    async def _get(self, key: str) -> bytes | None: ...

    @abstractmethod
    async def _set(self, key: str, value: bytes) -> None: ...

    @abstractmethod
    async def clear(self) -> None: ...

    @abstractmethod
    async def size(self) -> int: ...

    async def stats(self) -> CacheStats:
        return CacheStats(self._hits, self._misses, await self.size())

    async def aclose(self) -> None:
        return None
