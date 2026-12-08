from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from modelyard.config import ModelPrice
from modelyard.exceptions import UnsupportedFeatureError
from modelyard.schemas.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest
from modelyard.schemas.completions import Completion, CompletionRequest
from modelyard.schemas.embeddings import CreateEmbeddingResponse, EmbeddingRequest
from modelyard.schemas.models import Model

__all__ = ["Capability", "Provider", "ProviderCapabilities"]

Capability = Literal["chat", "completions", "embeddings"]


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    chat: bool = True
    completions: bool = True
    embeddings: bool = True

    def supports(self, capability: Capability) -> bool:
        return bool(getattr(self, capability))


class Provider(ABC):
    capabilities: ProviderCapabilities = ProviderCapabilities()
    is_local: bool = False

    def __init__(self, name: str):
        self.name = name

    def _unsupported(self, feature: str) -> UnsupportedFeatureError:
        return UnsupportedFeatureError(f"Provider '{self.name}' does not support {feature}.")

    def supports(self, capability: Capability) -> bool:
        return self.capabilities.supports(capability)

    async def serves(self, model: str) -> bool:
        return False

    def price(self, model: str) -> ModelPrice | None:
        return None

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        raise self._unsupported("chat completions")

    def stream_chat(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        raise self._unsupported("streaming chat completions")

    async def complete(self, request: CompletionRequest, model: str) -> Completion:
        raise self._unsupported("text completions")

    def stream_complete(self, request: CompletionRequest, model: str) -> AsyncIterator[Completion]:
        raise self._unsupported("streaming text completions")

    async def embed(self, request: EmbeddingRequest, model: str) -> CreateEmbeddingResponse:
        raise self._unsupported("embeddings")

    @abstractmethod
    async def list_models(self) -> list[Model]: ...

    async def aclose(self) -> None:
        return None
