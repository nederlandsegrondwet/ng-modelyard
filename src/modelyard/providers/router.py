from __future__ import annotations

import asyncio
import functools
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Final, Generic, TypeVar, cast

import structlog

from modelyard.config import RouteRule, RoutingSettings, RoutingStrategy
from modelyard.exceptions import (
    AllProvidersFailedError,
    CircuitOpenError,
    ContextLengthExceededError,
    DownloadError,
    GenerationTimeoutError,
    ModelLoadError,
    ModelNotFoundError,
    ModelyardError,
    OptionalDependencyError,
    ProviderError,
    QueueFullError,
    UnsupportedFeatureError,
)
from modelyard.providers.base import Capability, Provider
from modelyard.providers.circuit_breaker import CircuitBreaker
from modelyard.providers.retry import RetryPolicy, retry_async
from modelyard.schemas.models import Model

__all__ = ["LatencyTracker", "RouteCandidate", "RoutedResult", "RoutedStream", "Router"]

T = TypeVar("T")

_LOG = structlog.get_logger(__name__)
_FALLBACK_ERRORS: Final = (
    ProviderError,
    ModelNotFoundError,
    UnsupportedFeatureError,
    ContextLengthExceededError,
    QueueFullError,
    ModelLoadError,
    GenerationTimeoutError,
    OptionalDependencyError,
    DownloadError,
)
_LIST_TIMEOUT: Final = 10.0
_DEFAULT_ALIAS: Final = "default"


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    provider: Provider
    model: str


@dataclass(frozen=True, slots=True)
class RoutedResult(Generic[T]):
    value: T
    provider: str
    model: str
    latency: float


@dataclass(frozen=True, slots=True)
class RoutedStream(Generic[T]):
    stream: AsyncIterator[T]
    provider: str
    model: str


class LatencyTracker:
    def __init__(self, alpha: float = 0.3):
        self._alpha = alpha
        self._values: dict[str, float] = {}

    def record(self, provider: str, seconds: float) -> None:
        previous = self._values.get(provider)
        self._values[provider] = (
            seconds if previous is None else previous + self._alpha * (seconds - previous)
        )

    def get(self, provider: str) -> float | None:
        return self._values.get(provider)


class Router:
    def __init__(
        self,
        providers: Mapping[str, Provider],
        settings: RoutingSettings,
        *,
        retry: RetryPolicy,
        retry_overrides: Mapping[str, RetryPolicy] | None = None,
        breakers: Mapping[str, CircuitBreaker] | None = None,
        latency: LatencyTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._providers = dict(providers)
        self._settings = settings
        self._retry = retry
        self._retry_overrides = dict(retry_overrides or {})
        self._breakers = dict(breakers or {})
        self._latency = latency or LatencyTracker()
        self._clock = clock
        self._sleep = sleep

    @property
    def providers(self) -> Mapping[str, Provider]:
        return self._providers

    def _rule_for(self, model: str) -> RouteRule | None:
        return next(
            (rule for rule in self._settings.routes if fnmatchcase(model, rule.match)), None
        )

    async def _candidates(self, model: str) -> tuple[list[RouteCandidate], RoutingStrategy]:
        rule = self._rule_for(model)
        if rule is not None:
            targets = [
                RouteCandidate(self._providers[target.provider], target.model or model)
                for target in rule.targets
                if target.provider in self._providers
            ]
            return targets, rule.strategy or self._settings.strategy
        prefix, separator, rest = model.partition("/")
        if separator and prefix in self._providers and rest:
            return [RouteCandidate(self._providers[prefix], rest)], "explicit"
        ordered = sorted(self._providers.values(), key=lambda provider: not provider.is_local)
        matches = await asyncio.gather(*(provider.serves(model) for provider in ordered))
        serving = [
            RouteCandidate(provider, model)
            for provider, ok in zip(ordered, matches, strict=True)
            if ok
        ]
        return serving, self._settings.strategy

    def _order(
        self, candidates: list[RouteCandidate], strategy: RoutingStrategy
    ) -> list[RouteCandidate]:
        if strategy == "explicit":
            return candidates[:1]
        if strategy == "cheapest":
            return sorted(candidates, key=self._cost)
        if strategy == "fastest":
            return sorted(candidates, key=lambda c: self._latency.get(c.provider.name) or 0.0)
        return candidates

    @staticmethod
    def _cost(candidate: RouteCandidate) -> float:
        price = candidate.provider.price(candidate.model)
        return math.inf if price is None else price.input_per_million + price.output_per_million

    async def plan(self, model: str, capability: Capability) -> list[RouteCandidate]:
        if model == _DEFAULT_ALIAS and self._settings.default_model:
            model = self._settings.default_model
        candidates, strategy = await self._candidates(model)
        capable = [c for c in candidates if c.provider.supports(capability)]
        if not capable:
            if candidates:
                raise UnsupportedFeatureError(
                    f"No provider for '{model}' supports {capability}.", param="model"
                )
            raise ModelNotFoundError(model)
        return self._order(capable, strategy)

    def _policy(self, provider: str) -> RetryPolicy:
        return self._retry_overrides.get(provider, self._retry)

    def _admit(self, candidate: RouteCandidate) -> None:
        breaker = self._breakers.get(candidate.provider.name)
        if breaker is not None:
            breaker.check()

    def _record(
        self, candidate: RouteCandidate, error: ModelyardError | None, started: float
    ) -> None:
        name = candidate.provider.name
        breaker = self._breakers.get(name)
        failed = isinstance(error, ProviderError) and error.retryable
        if breaker is not None:
            breaker.record_failure() if failed else breaker.record_success()
        if error is None:
            self._latency.record(name, self._clock() - started)
        else:
            _LOG.warning(
                "provider_failed", provider=name, model=candidate.model, error=error.message[:300]
            )

    @staticmethod
    def _exhausted(model: str, errors: Sequence[ModelyardError]) -> ModelyardError:
        return errors[0] if len(errors) == 1 else AllProvidersFailedError(model, errors)

    async def execute(
        self, model: str, capability: Capability, call: Callable[[Provider, str], Awaitable[T]]
    ) -> RoutedResult[T]:
        errors: list[ModelyardError] = []
        for candidate in await self.plan(model, capability):
            try:
                self._admit(candidate)
            except CircuitOpenError as error:
                errors.append(error)
                continue
            started = self._clock()
            try:
                value = await retry_async(
                    functools.partial(call, candidate.provider, candidate.model),
                    self._policy(candidate.provider.name),
                    sleep=self._sleep,
                )
            except _FALLBACK_ERRORS as error:
                self._record(candidate, error, started)
                errors.append(error)
                continue
            self._record(candidate, None, started)
            return RoutedResult(
                value, candidate.provider.name, candidate.model, self._clock() - started
            )
        raise self._exhausted(model, errors)

    async def execute_stream(
        self, model: str, capability: Capability, call: Callable[[Provider, str], AsyncIterator[T]]
    ) -> RoutedStream[T]:
        errors: list[ModelyardError] = []
        for candidate in await self.plan(model, capability):
            try:
                self._admit(candidate)
            except CircuitOpenError as error:
                errors.append(error)
                continue
            started = self._clock()
            try:
                stream, first = await retry_async(
                    functools.partial(_open, call, candidate),
                    self._policy(candidate.provider.name),
                    sleep=self._sleep,
                )
            except _FALLBACK_ERRORS as error:
                self._record(candidate, error, started)
                errors.append(error)
                continue
            self._record(candidate, None, started)
            return RoutedStream(_chain(first, stream), candidate.provider.name, candidate.model)
        raise self._exhausted(model, errors)

    async def list_models(self) -> list[Model]:
        async def fetch(provider: Provider) -> list[Model]:
            try:
                models = await asyncio.wait_for(provider.list_models(), timeout=_LIST_TIMEOUT)
            except (ModelyardError, TimeoutError) as error:
                _LOG.warning("list_models_failed", provider=provider.name, error=str(error)[:200])
                return []
            if provider.is_local:
                return models
            return [
                model.model_copy(update={"id": f"{provider.name}/{model.id}"}) for model in models
            ]

        results = await asyncio.gather(*(fetch(provider) for provider in self._providers.values()))
        virtual = [
            Model(id=rule.match, created=0, owned_by="modelyard")
            for rule in self._settings.routes
            if not any(character in rule.match for character in "*?[")
        ]
        seen: dict[str, Model] = {}
        for model in [*virtual, *(item for group in results for item in group)]:
            seen.setdefault(model.id, model)
        return list(seen.values())


_EMPTY: Final = object()


async def _open(
    call: Callable[[Provider, str], AsyncIterator[T]], candidate: RouteCandidate
) -> tuple[AsyncIterator[T], object]:
    stream = call(candidate.provider, candidate.model)
    try:
        first: object = await anext(stream)
    except StopAsyncIteration:
        return stream, _EMPTY
    except BaseException:
        await _close(stream)
        raise
    return stream, first


async def _close(stream: AsyncIterator[object]) -> None:
    closer = getattr(stream, "aclose", None)
    if closer is not None:
        await closer()


async def _chain(first: object, stream: AsyncIterator[T]) -> AsyncIterator[T]:
    try:
        if first is not _EMPTY:
            yield cast(T, first)
        async for item in stream:
            yield item
    finally:
        await _close(stream)
