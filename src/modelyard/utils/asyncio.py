from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import Executor
from typing import Any, Final, TypeVar, cast

from modelyard.exceptions import GenerationTimeoutError

__all__ = ["await_completion", "iterate_in_thread", "run_blocking", "run_with_deadline"]

T = TypeVar("T")

_END: Final = object()


async def run_blocking(
    executor: Executor | None, function: Callable[..., T], *args: Any, **kwargs: Any
) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, functools.partial(function, *args, **kwargs))


async def await_completion(future: asyncio.Future[Any]) -> None:
    cancelled = False
    while not future.done():
        try:
            await asyncio.wait({future})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def run_with_deadline(
    executor: Executor | None,
    function: Callable[[threading.Event], T],
    time_limit: float,
) -> T:
    cancel = threading.Event()
    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(executor, function, cancel)
    try:
        return await asyncio.wait_for(asyncio.shield(future), timeout=time_limit)
    except TimeoutError as error:
        raise GenerationTimeoutError(
            f"Generation exceeded {time_limit:.0f}s and was stopped."
        ) from error
    finally:
        cancel.set()
        await await_completion(future)


async def iterate_in_thread(
    executor: Executor | None,
    factory: Callable[[threading.Event], Iterator[T]],
    *,
    time_limit: float,
) -> AsyncIterator[T]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[object, BaseException | None]] = asyncio.Queue()
    cancel = threading.Event()

    def publish(item: object, error: BaseException | None = None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (item, error))
        except RuntimeError:
            cancel.set()

    def produce() -> None:
        try:
            for item in factory(cancel):
                if cancel.is_set():
                    break
                publish(item)
        except BaseException as error:  # noqa: BLE001
            publish(_END, error)
            return
        publish(_END)

    future = loop.run_in_executor(executor, produce)
    deadline = loop.time() + time_limit
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise GenerationTimeoutError(
                    f"Generation exceeded {time_limit:.0f}s and was stopped."
                )
            try:
                item, error = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                continue
            if item is _END:
                if error is not None:
                    raise error
                return
            yield cast(T, item)
    finally:
        cancel.set()
        await await_completion(future)
