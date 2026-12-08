"""Per-model admission control: bounded concurrency plus a bounded waiting queue."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from modelyard.exceptions import QueueFullError

__all__ = ["QueueStats", "RequestQueue"]


@dataclass(frozen=True, slots=True)
class QueueStats:
    """Point-in-time queue occupancy."""

    active: int
    waiting: int
    concurrency: int
    max_waiting: int


class RequestQueue:
    """Admit at most ``concurrency`` requests at once and at most ``max_waiting`` waiters.

    Requests beyond that, or waiters that exceed ``timeout``, get :class:`QueueFullError`.
    """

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
        """Current occupancy."""
        return QueueStats(self._active, self._waiting, self._concurrency, self._max_waiting)

    @property
    def idle(self) -> bool:
        """True when nothing is running or waiting."""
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
        """Hold one execution slot for the duration of the block.

        Raises:
            QueueFullError: If the queue is full or the wait times out.
        """
        await self._admit()
        self._active += 1
        try:
            yield
        finally:
            self._active -= 1
            self._semaphore.release()
