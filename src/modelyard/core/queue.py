from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from modelyard.exceptions import QueueFullError

__all__ = ["QueueStats", "RequestQueue"]


@dataclass(frozen=True, slots=True)
class QueueStats:
    active: int
    waiting: int
    concurrency: int
    max_waiting: int


class RequestQueue:
    def __init__(self, name: str, *, concurrency: int, max_waiting: int, timeout: float):
        if concurrency < 1 or max_waiting < 0 or timeout <= 0:
            raise ValueError("invalid queue limits")
        self._name = name
        self._concurrency = concurrency
        self._max_waiting = max_waiting
        self._timeout = timeout
        self._semaphore = asyncio.Semaphore(concurrency)
        self._active = 0
        self._waiting = 0

    @property
    def stats(self) -> QueueStats:
        return QueueStats(self._active, self._waiting, self._concurrency, self._max_waiting)

    @property
    def idle(self) -> bool:
        return self._active == 0 and self._waiting == 0

    async def _admit(self) -> None:
        if self._semaphore.locked() and self._waiting >= self._max_waiting:
            raise QueueFullError(self._name)
        self._waiting += 1
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._timeout)
        except TimeoutError as error:
            raise QueueFullError(self._name, retry_after=self._timeout) from error
        finally:
            self._waiting -= 1

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self._admit()
        self._active += 1
        try:
            yield
        finally:
            self._active -= 1
            self._semaphore.release()
