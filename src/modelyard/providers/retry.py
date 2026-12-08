from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from modelyard.config import RetrySettings
from modelyard.exceptions import ProviderError

__all__ = ["RetryPolicy", "is_retryable", "retry_async"]

T = TypeVar("T")
Sleep = Callable[[float], Awaitable[None]]

_RANDOM = random.SystemRandom()


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.25
    max_delay: float = 8.0

    @classmethod
    def from_settings(cls, settings: RetrySettings) -> RetryPolicy:
        return cls(settings.max_attempts, settings.base_delay, settings.max_delay)

    def delay(self, attempt: int, rng: random.Random = _RANDOM) -> float:
        ceiling = min(self.max_delay, self.base_delay * (2**attempt))
        return rng.uniform(0.0, ceiling)


def is_retryable(error: BaseException) -> bool:
    return isinstance(error, ProviderError) and error.retryable


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    should_retry: Callable[[BaseException], bool] = is_retryable,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random = _RANDOM,
) -> T:
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as error:
            attempt += 1
            if attempt >= policy.max_attempts or not should_retry(error):
                raise
            await sleep(policy.delay(attempt - 1, rng))
