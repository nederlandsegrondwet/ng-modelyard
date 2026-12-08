from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from modelyard.exceptions import ProviderError, UnsupportedFeatureError
from modelyard.providers.base import ProviderCapabilities
from modelyard.providers.openai_compatible import OpenAICompatibleProvider
from modelyard.schemas.chat import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    FinishReason,
    ImageContentPart,
    JsonObjectFormat,
    JsonSchemaFormat,
    NamedToolChoice,
    TextContentPart,
    ToolCall,
    ToolCallDelta,
    ToolCallFunction,
    ToolCallFunctionDelta,
    ToolMessage,
    UserMessage,
    message_text,
)
from modelyard.schemas.common import Usage, new_id, unix_time
from modelyard.schemas.models import Model

__all__ = ["AnthropicProvider", "build_messages_body"]

ANTHROPIC_VERSION: Final = "2023-06-01"
DEFAULT_MAX_TOKENS: Final = 4096
STRUCTURED_TOOL: Final = "json_response"
_STOP_REASONS: Final[dict[str, FinishReason]] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
    "pause_turn": "stop",
}
_DATA_URL: Final = re.compile(
    r"^data:(image/[a-z0-9.+\-]+);base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE
)


def _image_block(part: ImageContentPart) -> dict[str, Any]:
    match = _DATA_URL.fullmatch(part.image_url.url)
    if match:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": match.group(1).lower(),
                "data": match.group(2),
            },
        }
    if part.image_url.url.startswith("https://"):
        return {"type": "image", "source": {"type": "url", "url": part.image_url.url}}
    raise UnsupportedFeatureError(
        "Images must be https URLs or base64 data URLs.", param="messages"
    )


def _user_blocks(message: UserMessage) -> list[dict[str, Any]]:
    if isinstance(message.content, str):
        return [{"type": "text", "text": message.content}]
    return [
        {"type": "text", "text": part.text}
        if isinstance(part, TextContentPart)
        else _image_block(part)
        for part in message.content
    ]


def _assistant_blocks(message: AssistantMessage) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    text = message_text(message)
    if text:
        blocks.append({"type": "text", "text": text})
    for call in message.tool_calls or []:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {"raw": call.function.arguments}
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.function.name, "input": arguments}
        )
    return blocks


def _convert(message: ChatMessage) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(message, AssistantMessage):
        return "assistant", _assistant_blocks(message)
    if isinstance(message, ToolMessage):
        result = {
            "type": "tool_result",
            "tool_use_id": message.tool_call_id,
            "content": message_text(message),
        }
        return "user", [result]
    if isinstance(message, UserMessage):
        return "user", _user_blocks(message)
    return "user", [{"type": "text", "text": message_text(message)}]


def convert_messages(messages: Sequence[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
    system = "\n\n".join(
        message_text(message) for message in messages if message.role in ("system", "developer")
    )
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role in ("system", "developer"):
            continue
        role, blocks = _convert(message)
        if not blocks:
            continue
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"].extend(blocks)
        else:
            converted.append({"role": role, "content": blocks})
    return system or None, converted


def _structured_schema(request: ChatCompletionRequest) -> dict[str, Any] | None:
    response_format = request.response_format
    if isinstance(response_format, JsonSchemaFormat):
        return response_format.json_schema.schema_ or {"type": "object"}
    if isinstance(response_format, JsonObjectFormat):
        return {"type": "object"}
    return None


def _tools(request: ChatCompletionRequest) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    tools = [
        {
            "name": tool.function.name,
            "description": tool.function.description or "",
            "input_schema": tool.function.parameters or {"type": "object", "properties": {}},
        }
        for tool in request.tools or []
    ]
    choice = request.tool_choice
    if not tools or choice is None:
        mapped: dict[str, Any] | None = {"type": "auto"} if tools else None
    elif isinstance(choice, NamedToolChoice):
        mapped = {"type": "tool", "name": choice.function.name}
    else:
        mapped = {"auto": {"type": "auto"}, "required": {"type": "any"}, "none": {"type": "none"}}[
            choice
        ]
    if mapped is not None and request.parallel_tool_calls is False and mapped["type"] != "none":
        mapped["disable_parallel_tool_use"] = True
    return tools, mapped


def _reject_unsupported(request: ChatCompletionRequest) -> None:
    if request.n != 1:
        raise UnsupportedFeatureError("Anthropic does not support n > 1.", param="n")
    if request.logprobs or request.top_logprobs:
        raise UnsupportedFeatureError("Anthropic does not return logprobs.", param="logprobs")
    if request.logit_bias:
        raise UnsupportedFeatureError("Anthropic does not support logit_bias.", param="logit_bias")


def build_messages_body(request: ChatCompletionRequest, model: str) -> dict[str, Any]:
    _reject_unsupported(request)
    system, messages = convert_messages(request.messages)
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": request.requested_max_tokens or DEFAULT_MAX_TOKENS,
        "messages": messages,
    }
    optional = {
        "system": system,
        "temperature": min(request.temperature, 1.0) if request.temperature is not None else None,
        "top_p": request.top_p,
        "stop_sequences": [request.stop] if isinstance(request.stop, str) else request.stop,
        "metadata": {"user_id": request.user} if request.user else None,
        "stream": True if request.stream else None,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    tools, tool_choice = _tools(request)
    schema = _structured_schema(request)
    if schema is not None:
        if tools:
            raise UnsupportedFeatureError(
                "Combining tools with response_format is not supported for Anthropic.",
                param="response_format",
            )
        tools = [
            {"name": STRUCTURED_TOOL, "description": "Return the answer.", "input_schema": schema}
        ]
        tool_choice = {"type": "tool", "name": STRUCTURED_TOOL}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice
    return body


def _usage(payload: dict[str, Any]) -> Usage:
    usage = payload.get("usage") or {}
    prompt = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
    prompt += int(usage.get("cache_creation_input_tokens") or 0)
    completion = int(usage.get("output_tokens") or 0)
    return Usage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


def to_chat_completion(payload: Any, model: str, structured: bool) -> ChatCompletion:
    if not isinstance(payload, dict):
        raise ProviderError("unexpected response shape", provider="anthropic")
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in payload.get("content") or []:
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif (
            block.get("type") == "tool_use" and structured and block.get("name") == STRUCTURED_TOOL
        ):
            texts.append(json.dumps(block.get("input") or {}, ensure_ascii=False))
        elif block.get("type") == "tool_use":
            arguments = json.dumps(block.get("input") or {}, ensure_ascii=False)
            calls.append(
                ToolCall(
                    id=str(block["id"]),
                    function=ToolCallFunction(name=str(block["name"]), arguments=arguments),
                )
            )
    finish = _STOP_REASONS.get(str(payload.get("stop_reason")), "stop")
    if structured and finish == "tool_calls":
        finish = "stop"
    message = ChatCompletionMessage(content="".join(texts) or None, tool_calls=calls or None)
    return ChatCompletion(
        id=str(payload.get("id") or new_id("chatcmpl")),
        created=unix_time(),
        model=str(payload.get("model") or model),
        choices=[Choice(index=0, message=message, finish_reason=finish)],
        usage=_usage(payload),
    )


@dataclass
class _StreamState:
    model: str
    structured: bool
    include_usage: bool
    completion_id: str = field(default_factory=lambda: new_id("chatcmpl"))
    created: int = field(default_factory=unix_time)
    tool_indexes: dict[int, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def chunk(self, delta: ChoiceDelta, finish: FinishReason | None = None) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=self.completion_id,
            created=self.created,
            model=self.model,
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish)],
        )

    def usage_chunk(self) -> ChatCompletionChunk:
        total = self.prompt_tokens + self.completion_tokens
        return ChatCompletionChunk(
            id=self.completion_id,
            created=self.created,
            model=self.model,
            choices=[],
            usage=Usage(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=total,
            ),
        )

    def handle(self, event: dict[str, Any]) -> list[ChatCompletionChunk]:
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            self.prompt_tokens = _usage(message).prompt_tokens
            return [self.chunk(ChoiceDelta(role="assistant", content=""))]
        if kind == "content_block_start":
            return self._block_start(int(event.get("index", 0)), event.get("content_block") or {})
        if kind == "content_block_delta":
            return self._block_delta(int(event.get("index", 0)), event.get("delta") or {})
        if kind == "message_delta":
            self.completion_tokens = int((event.get("usage") or {}).get("output_tokens") or 0)
            reason = _STOP_REASONS.get(str((event.get("delta") or {}).get("stop_reason")), "stop")
            finish: FinishReason = "stop" if self.structured and reason == "tool_calls" else reason
            return [self.chunk(ChoiceDelta(), finish)]
        if kind == "message_stop" and self.include_usage:
            return [self.usage_chunk()]
        return []

    def _block_start(self, index: int, block: dict[str, Any]) -> list[ChatCompletionChunk]:
        if block.get("type") != "tool_use" or self.structured:
            return []
        position = len(self.tool_indexes)
        self.tool_indexes[index] = position
        delta = ToolCallDelta(
            index=position,
            id=str(block.get("id")),
            type="function",
            function=ToolCallFunctionDelta(name=str(block.get("name")), arguments=""),
        )
        return [self.chunk(ChoiceDelta(tool_calls=[delta]))]

    def _block_delta(self, index: int, delta: dict[str, Any]) -> list[ChatCompletionChunk]:
        if delta.get("type") == "text_delta":
            return [self.chunk(ChoiceDelta(content=str(delta.get("text", ""))))]
        if delta.get("type") != "input_json_delta":
            return []
        partial = str(delta.get("partial_json", ""))
        if self.structured:
            return [self.chunk(ChoiceDelta(content=partial))]
        position = self.tool_indexes.get(index, 0)
        call = ToolCallDelta(index=position, function=ToolCallFunctionDelta(arguments=partial))
        return [self.chunk(ChoiceDelta(tool_calls=[call]))]


class AnthropicProvider(OpenAICompatibleProvider):
    capabilities = ProviderCapabilities(chat=True, completions=False, embeddings=False)

    def _headers(self) -> dict[str, str]:
        headers = dict(self._settings.extra_headers)
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if self._settings.api_key is not None:
            headers["x-api-key"] = self._settings.api_key.get_secret_value()
        return headers

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        body = build_messages_body(request.model_copy(update={"stream": False}), model)
        payload = await self._post("/v1/messages", body)
        return to_chat_completion(payload, model, _structured_schema(request) is not None)

    async def stream_chat(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        include_usage = bool(request.stream_options and request.stream_options.include_usage)
        state = _StreamState(model, _structured_schema(request) is not None, include_usage)
        body = build_messages_body(request.model_copy(update={"stream": True}), model)
        async for event in self._stream("/v1/messages", body):
            if isinstance(event, dict):
                for chunk in state.handle(event):
                    yield chunk

    async def list_models(self) -> list[Model]:
        if self._settings.models:
            return [
                Model(id=model, created=0, owned_by=self.name) for model in self._settings.models
            ]
        payload = await self._get("/v1/models")
        items = payload.get("data", []) if isinstance(payload, dict) else []
        return [
            Model(id=str(item["id"]), created=0, owned_by=self.name)
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]
