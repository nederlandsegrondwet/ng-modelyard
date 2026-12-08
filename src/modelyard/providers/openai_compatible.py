from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, Final, TypeVar

import httpx
import pydantic

from modelyard.config import ModelPrice, ProviderSettings
from modelyard.exceptions import ModelyardError, ProviderError, ProviderTimeoutError
from modelyard.providers.base import Provider, ProviderCapabilities
from modelyard.providers.http import iter_sse, read_json, read_limited
from modelyard.schemas.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest
from modelyard.schemas.common import new_id, unix_time
from modelyard.schemas.completions import Completion, CompletionRequest
from modelyard.schemas.embeddings import CreateEmbeddingResponse, EmbeddingRequest
from modelyard.schemas.models import Model

__all__ = ["OpenAICompatibleProvider", "normalize_completion_payload"]

ResponseT = TypeVar("ResponseT", bound=pydantic.BaseModel)

_FINISH_REASONS: Final = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)
_ERROR_BODY_LIMIT: Final = 64 * 1024
_DONE: Final = "[DONE]"


def normalize_completion_payload(payload: Any, model: str, prefix: str) -> Any:
    if not isinstance(payload, dict):
        return payload
    payload.setdefault("id", new_id(prefix))
    payload.setdefault("created", unix_time())
    payload.setdefault("model", model)
    for choice in payload.get("choices") or []:
        if isinstance(choice, dict):
            reason = choice.get("finish_reason")
            if reason is not None and reason not in _FINISH_REASONS:
                choice["finish_reason"] = "stop"
    return payload


def _error_message(raw: bytes) -> str:
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw[:300].decode("utf-8", "replace")
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("type") or "unknown error")[:500]
    if isinstance(error, str):
        return error[:500]
    return str(body)[:300]


class OpenAICompatibleProvider(Provider):
    capabilities = ProviderCapabilities()

    def __init__(self, name: str, settings: ProviderSettings, client: httpx.AsyncClient):
        super().__init__(name)
        self._settings = settings
        self._client = client
        self._base_url = settings.effective_base_url

    def _headers(self) -> dict[str, str]:
        headers = dict(self._settings.extra_headers)
        if self._settings.api_key is not None:
            headers["Authorization"] = f"Bearer {self._settings.api_key.get_secret_value()}"
        return headers

    async def serves(self, model: str) -> bool:
        return model in self._settings.models

    def price(self, model: str) -> ModelPrice | None:
        return self._settings.prices.get(model)

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    @asynccontextmanager
    async def _guard(self) -> AsyncIterator[None]:
        try:
            yield
        except ModelyardError:
            raise
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError("request timed out", provider=self.name) from error
        except httpx.HTTPError as error:
            raise ProviderError(
                f"connection failed ({type(error).__name__})", provider=self.name
            ) from error
        except ValueError as error:
            raise ProviderError(f"invalid response: {error}", provider=self.name) from error

    async def _check(self, response: httpx.Response) -> None:
        if response.status_code < 300:
            return
        if response.status_code < 400:
            raise ProviderError(
                f"unexpected redirect (HTTP {response.status_code}); redirects are not followed",
                provider=self.name,
                upstream_status=response.status_code,
            )
        message = _error_message(await read_limited(response, _ERROR_BODY_LIMIT))
        raise ProviderError(
            f"HTTP {response.status_code}: {message}",
            provider=self.name,
            upstream_status=response.status_code,
        )

    def _parse(self, model_type: type[ResponseT], payload: Any) -> ResponseT:
        try:
            return model_type.model_validate(payload)
        except pydantic.ValidationError as error:
            raise ProviderError(
                f"response did not match the expected schema ({error.error_count()} errors)",
                provider=self.name,
            ) from error

    async def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        return await self._request("POST", path, body)

    async def _get(self, path: str) -> Any:
        return await self._request("GET", path, None)

    async def _request(self, method: str, path: str, body: Mapping[str, Any] | None) -> Any:
        async with self._guard():
            request = self._client.build_request(
                method, self._url(path), json=body, headers=self._headers()
            )
            response = await self._client.send(request, stream=True)
            try:
                await self._check(response)
                return await read_json(response)
            finally:
                await response.aclose()

    async def _stream(self, path: str, body: Mapping[str, Any]) -> AsyncIterator[Any]:
        async with self._guard():
            request = self._client.build_request(
                "POST", self._url(path), json=body, headers=self._headers()
            )
            response = await self._client.send(request, stream=True)
            try:
                await self._check(response)
                async for event in iter_sse(response):
                    if event.data.strip() == _DONE:
                        return
                    payload = json.loads(event.data)
                    if isinstance(payload, dict) and payload.get("error"):
                        raise ProviderError(_error_message(event.data.encode()), provider=self.name)
                    yield payload
            finally:
                await response.aclose()

    def _body(self, request: pydantic.BaseModel, model: str) -> dict[str, Any]:
        body = request.model_dump(mode="json", exclude_none=True, by_alias=True)
        body["model"] = model
        return body

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        payload = await self._post("/chat/completions", self._body(request, model))
        return self._parse(ChatCompletion, normalize_completion_payload(payload, model, "chatcmpl"))

    async def stream_chat(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        async for payload in self._stream("/chat/completions", self._body(request, model)):
            normalized = normalize_completion_payload(payload, model, "chatcmpl")
            yield self._parse(ChatCompletionChunk, normalized)

    async def complete(self, request: CompletionRequest, model: str) -> Completion:
        if not self.capabilities.completions:
            raise self._unsupported("text completions")
        payload = await self._post("/completions", self._body(request, model))
        return self._parse(Completion, normalize_completion_payload(payload, model, "cmpl"))

    async def stream_complete(
        self, request: CompletionRequest, model: str
    ) -> AsyncIterator[Completion]:
        if not self.capabilities.completions:
            raise self._unsupported("text completions")
        async for payload in self._stream("/completions", self._body(request, model)):
            yield self._parse(Completion, normalize_completion_payload(payload, model, "cmpl"))

    async def embed(self, request: EmbeddingRequest, model: str) -> CreateEmbeddingResponse:
        if not self.capabilities.embeddings:
            raise self._unsupported("embeddings")
        payload = await self._post("/embeddings", self._body(request, model))
        if isinstance(payload, dict):
            payload.setdefault("model", model)
        return self._parse(CreateEmbeddingResponse, payload)

    async def list_models(self) -> list[Model]:
        if self._settings.models:
            return [
                Model(id=model, created=0, owned_by=self.name) for model in self._settings.models
            ]
        payload = await self._get("/models")
        items = payload.get("data", []) if isinstance(payload, dict) else []
        return [
            Model(id=str(item["id"]), created=int(item.get("created") or 0), owned_by=self.name)
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    async def aclose(self) -> None:
        await self._client.aclose()
