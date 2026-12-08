from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence

from modelyard.exceptions import KnowledgeBaseError

__all__ = ["EmbedFunction", "Embedder", "FunctionEmbedder", "normalize"]

EmbedFunction = Callable[[list[str]], Awaitable[list[list[float]]]]


def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0 or not math.isfinite(norm):
        raise KnowledgeBaseError("The embedding model returned an empty or invalid vector.")
    return [value / norm for value in vector]


class Embedder(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...


class FunctionEmbedder(Embedder):
    def __init__(
        self,
        model_id: str,
        function: EmbedFunction,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 32,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._model_id = model_id
        self._function = function
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size

    @property
    def model_id(self) -> str:
        return self._model_id

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = await self._function(texts)
        if len(vectors) != len(texts):
            raise KnowledgeBaseError("The embedding model returned a different number of vectors.")
        return [normalize(vector) for vector in vectors]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prefixed = [f"{self._document_prefix}{text}" for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(prefixed), self._batch_size):
            vectors.extend(await self._embed(prefixed[start : start + self._batch_size]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([f"{self._query_prefix}{text}"]))[0]
