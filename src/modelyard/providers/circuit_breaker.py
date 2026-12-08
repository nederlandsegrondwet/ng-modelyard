from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum

from modelyard.config import CircuitBreakerSettings
from modelyard.exceptions import CircuitOpenError

__all__ = ["CircuitBreaker", "CircuitState"]


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._name = name
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_started: float | None = None

    @classmethod
    def from_settings(
        cls,
        name: str,
        settings: CircuitBreakerSettings,
        clock: Callable[[], float] = time.monotonic,
    ) -> CircuitBreaker:
        return cls(
            name,
            failure_threshold=settings.failure_threshold,
            cooldown_seconds=settings.cooldown_seconds,
            clock=clock,
        )

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if self._clock() - self._opened_at >= self._cooldown:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    def check(self) -> None:
        state = self.state
        if state is CircuitState.CLOSED:
            return
        now = self._clock()
        trial_stale = self._trial_started is None or now - self._trial_started >= self._cooldown
        if state is CircuitState.HALF_OPEN and trial_stale:
            self._trial_started = now
            return
        remaining = self._cooldown - (now - (self._opened_at or 0.0))
        raise CircuitOpenError(self._name, retry_after=max(remaining, 1.0))

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._trial_started = None

    def record_failure(self) -> None:
        self._trial_started = None
        if self._opened_at is not None:
            self._opened_at = self._clock()
            return
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = self._clock()
