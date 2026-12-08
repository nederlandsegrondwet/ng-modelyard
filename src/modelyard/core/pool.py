"""LRU pool of loaded local models with single-flight loading and per-model request queues."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Executor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

from modelyard.core.engine import EngineFactory, EngineSpec, InferenceEngine
from modelyard.core.queue import QueueStats, RequestQueue
from modelyard.exceptions import ModelLoadError, ModelyardError, QueueFullError, ValidationError

__all__ = ["LoadedModelInfo", "ModelPool", "SpecFactory"]

SpecFactory = Callable[[], EngineSpec]


@dataclass(slots=True)
class _Entry:
    key: str
    replicas: list[InferenceEngine]
    queue: RequestQueue
    free: list[InferenceEngine] = field(default_factory=list)
    users: int = 0


@dataclass(frozen=True, slots=True)
class LoadedModelInfo:
    """A model currently held in memory."""

    key: str
    replicas: int
    queue: QueueStats


class ModelPool:
    """Keep at most ``max_loaded`` models in memory, evicting the least recently used idle one.

    Each model gets ``replicas`` engine instances so that up to that many requests run in
    parallel; further requests wait in a bounded :class:`RequestQueue`.
    """

    def __init__(
        self,
        factory: EngineFactory,
        executor: Executor,
        *,
        max_loaded: int = 1,
        replicas: int = 1,
        max_waiting: int = 16,
        queue_timeout: float = 60.0,
        load_timeout: float = 300.0,
    ):
        self._factory = factory
        self._executor = executor
        self._max_loaded = max_loaded
        self._replicas = replicas
        self._max_waiting = max_waiting
        self._queue_timeout = queue_timeout
        self._load_timeout = load_timeout
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._loading: dict[str, asyncio.Task[_Entry]] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    def loaded(self) -> list[LoadedModelInfo]:
        """Describe loaded models, least recently used first."""
        return [
            LoadedModelInfo(entry.key, len(entry.replicas), entry.queue.stats)
            for entry in self._entries.values()
        ]

    @asynccontextmanager
    async def acquire(self, key: str, spec_factory: SpecFactory) -> AsyncIterator[InferenceEngine]:
        """Yield an exclusive engine for ``key``, loading it with ``spec_factory`` if needed.

        Raises:
            QueueFullError: If the model queue is full or every loaded model is busy.
            ModelLoadError: If loading fails or times out.
        """
        entry = await self._checkout(key, spec_factory)
        try:
            async with entry.queue.slot():
                engine = entry.free.pop()
                try:
                    yield engine
                finally:
                    entry.free.append(engine)
        finally:
            entry.users -= 1

    async def _checkout(self, key: str, spec_factory: SpecFactory) -> _Entry:
        while True:
            async with self._lock:
                if self._closed:
                    raise ModelLoadError("The model pool is shutting down.")
                entry = self._entries.get(key)
                if entry is not None:
                    entry.users += 1
                    self._entries.move_to_end(key)
                    return entry
                task = self._loading.get(key)
                if task is None:
                    victims = self._evict_for(key)
                    task = asyncio.create_task(self._load(key, spec_factory, victims))
                    task.add_done_callback(lambda done, name=key: self._finish_load(name, done))
                    self._loading[key] = task
            await asyncio.shield(task)

    def _evict_for(self, key: str) -> list[_Entry]:
        victims: list[_Entry] = []
        while len(self._entries) + len(self._loading) >= self._max_loaded:
            idle = next(
                (entry for entry in self._entries.values() if entry.users == 0), None
            )
            if idle is None:
                raise QueueFullError(key)
            del self._entries[idle.key]
            victims.append(idle)
        return victims

    def _finish_load(self, key: str, task: asyncio.Task[_Entry]) -> None:
        if self._loading.get(key) is task:
            del self._loading[key]
        if task.cancelled() or task.exception() is not None:
            return
        entry = task.result()
        if self._closed:
            self._executor.submit(_close_all, entry.replicas)
            return
        self._entries[key] = entry

    async def _load(self, key: str, spec_factory: SpecFactory, victims: list[_Entry]) -> _Entry:
        for victim in victims:
            await self._close_entry(victim)
        loop = asyncio.get_running_loop()
        try:
            spec = await loop.run_in_executor(self._executor, spec_factory)
        except ModelyardError:
            raise
        except OSError as error:
            raise ModelLoadError(f"Could not prepare model '{key}': {error}") from error
        replicas: list[InferenceEngine] = []
        try:
            for _ in range(self._replicas):
                replicas.append(await self._load_replica(spec))
        except BaseException:
            await loop.run_in_executor(self._executor, _close_all, replicas)
            raise
        queue = RequestQueue(
            key,
            concurrency=len(replicas),
            max_waiting=self._max_waiting,
            timeout=self._queue_timeout,
        )
        return _Entry(key=key, replicas=replicas, queue=queue, free=list(replicas))

    async def _load_replica(self, spec: EngineSpec) -> InferenceEngine:
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._executor, self._factory, spec)
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=self._load_timeout)
        except TimeoutError as error:
            future.add_done_callback(self._discard_late_engine)
            raise ModelLoadError(
                f"Loading '{spec.model_id}' exceeded {self._load_timeout:.0f}s."
            ) from error
        except ModelyardError:
            raise
        except Exception as error:
            raise ModelLoadError(f"Could not load '{spec.model_id}': {error}") from error

    def _discard_late_engine(self, future: asyncio.Future[InferenceEngine]) -> None:
        if not future.cancelled() and future.exception() is None:
            self._executor.submit(_close_all, [future.result()])

    async def _close_entry(self, entry: _Entry) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, _close_all, entry.replicas)

    async def unload(self, key: str) -> bool:
        """Unload an idle model. Returns False if it is not loaded.

        Raises:
            ValidationError: If the model is currently serving requests.
        """
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            if entry.users:
                raise ValidationError(f"Model '{key}' is busy and cannot be unloaded now.")
            del self._entries[key]
        await self._close_entry(entry)
        return True

    async def close(self) -> None:
        """Stop accepting work, wait for pending loads and unload every model."""
        async with self._lock:
            self._closed = True
            pending = list(self._loading.values())
            entries = list(self._entries.values())
            self._entries.clear()
        for task in pending:
            with suppress(ModelyardError, asyncio.CancelledError):
                await task
        for entry in entries:
            await self._close_entry(entry)


def _close_all(engines: list[InferenceEngine]) -> None:
    for engine in engines:
        engine.close()
