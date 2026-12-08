"""OpenAI-compatible chat completion request and response schemas."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, Field, ValidationInfo, model_validator

from modelyard.schemas.common import (
    ModelId,
    RequestLimits,
    ResponseModel,
    StopSequences,
    StreamOptions,
    StrictModel,
    Usage,
    check_json_depth,
    limits_from,
    validate_logit_bias,
    validate_stop,
)

__all__ = [
    "AssistantMessage",
    "AssistantToolCall",
    "ChatCompletion",
    "ChatCompletionChunk",
    "ChatCompletionMessage",
    "ChatCompletionRequest",
    "ChatMessage",
    "Choice",
    "ChoiceDelta",
    "ChunkChoice",
    "DeveloperMessage",
    "FinishReason",
    "FunctionCall",
    "FunctionDefinition",
    "ImageContentPart",
    "JsonObjectFormat",
    "JsonSchemaFormat",
    "JsonSchemaSpec",
    "NamedToolChoice",
    "ResponseFormat",
    "SystemMessage",
    "TextContentPart",
    "TextFormat",
    "ToolCall",
    "ToolCallDelta",
    "ToolCallFunction",
    "ToolCallFunctionDelta",
    "ToolChoice",
    "ToolDefinition",
    "ToolMessage",
    "UserMessage",
    "message_text",
]

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]
_IDENTIFIER = r"^[A-Za-z0-9_\-]{1,64}$"
JsonObject = Annotated[dict[str, Any], AfterValidator(check_json_depth)]


class TextContentPart(StrictModel):
    """A text content part."""

    type: Literal["text"]
    text: str


class ImageURL(StrictModel):
    """An image reference by URL or data URI."""

    url: str
    detail: Literal["auto", "low", "high"] = "auto"


class ImageContentPart(StrictModel):
    """An image content part."""

    type: Literal["image_url"]
    image_url: ImageURL


UserContentPart = Annotated[TextContentPart | ImageContentPart, Field(discriminator="type")]


class SystemMessage(StrictModel):
    """A system instruction."""

    role: Literal["system"]
    content: str | list[TextContentPart]
    name: str | None = Field(default=None, max_length=64)


class DeveloperMessage(StrictModel):
    """A developer instruction (treated like a system message by local models)."""

    role: Literal["developer"]
    content: str | list[TextContentPart]
    name: str | None = Field(default=None, max_length=64)


class UserMessage(StrictModel):
    """A user message."""

    role: Literal["user"]
    content: str | list[UserContentPart]
    name: str | None = Field(default=None, max_length=64)


class FunctionCall(StrictModel):
    """A function invocation proposed by the model in conversation history."""

    name: str = Field(pattern=_IDENTIFIER)
    arguments: str


class AssistantToolCall(StrictModel):
    """A tool call that appears in an assistant message sent back by the client."""

    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"] = "function"
    function: FunctionCall


class AssistantMessage(StrictModel):
    """A previous assistant turn."""

    role: Literal["assistant"]
    content: str | list[TextContentPart] | None = None
    name: str | None = Field(default=None, max_length=64)
    tool_calls: list[AssistantToolCall] | None = None
    refusal: str | None = None


class ToolMessage(StrictModel):
    """The result of a tool call, produced by the client."""

    role: Literal["tool"]
    content: str | list[TextContentPart]
    tool_call_id: str = Field(min_length=1, max_length=128)


ChatMessage = Annotated[
    SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


def message_text(message: ChatMessage) -> str:
    """Return the concatenated text of a message, ignoring non-text parts."""
    content = message.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content if isinstance(part, TextContentPart))


class FunctionDefinition(StrictModel):
    """A function the model may call."""

    name: str = Field(pattern=_IDENTIFIER)
    description: str | None = Field(default=None, max_length=8192)
    parameters: JsonObject | None = None
    strict: bool | None = None


class ToolDefinition(StrictModel):
    """A tool definition in OpenAI format."""

    type: Literal["function"]
    function: FunctionDefinition


class NamedToolChoiceFunction(StrictModel):
    """The function forced by a named tool choice."""

    name: str = Field(pattern=_IDENTIFIER)


class NamedToolChoice(StrictModel):
    """Force the model to call a specific function."""

    type: Literal["function"]
    function: NamedToolChoiceFunction


ToolChoice = Literal["none", "auto", "required"] | NamedToolChoice


class TextFormat(StrictModel):
    """Plain text output."""

    type: Literal["text"]


class JsonObjectFormat(StrictModel):
    """Any valid JSON object."""

    type: Literal["json_object"]


class JsonSchemaSpec(StrictModel):
    """A named JSON schema for structured output."""

    name: str = Field(pattern=_IDENTIFIER)
    description: str | None = Field(default=None, max_length=8192)
    schema_: JsonObject | None = Field(default=None, alias="schema")
    strict: bool | None = None


class JsonSchemaFormat(StrictModel):
    """JSON output constrained by a schema."""

    type: Literal["json_schema"]
    json_schema: JsonSchemaSpec


ResponseFormat = Annotated[
    TextFormat | JsonObjectFormat | JsonSchemaFormat, Field(discriminator="type")
]


class ChatCompletionRequest(StrictModel):
    """Request body for ``POST /v1/chat/completions``."""

    model: ModelId
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: StopSequences = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    logit_bias: dict[str, int] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    seed: int | None = None
    user: str | None = Field(default=None, max_length=256)
    response_format: ResponseFormat | None = None
    tools: list[ToolDefinition] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None

    @property
    def requested_max_tokens(self) -> int | None:
        """The completion token budget, preferring ``max_completion_tokens``."""
        return self.max_completion_tokens or self.max_tokens

    @model_validator(mode="after")
    def _apply_limits(self, info: ValidationInfo) -> Self:
        limits = limits_from(info)
        self._check_messages(limits)
        self._check_generation(limits)
        self._check_tools(limits)
        return self

    def _check_messages(self, limits: RequestLimits) -> None:
        if len(self.messages) > limits.max_messages:
            raise ValueError(f"messages: at most {limits.max_messages} messages are allowed")
        for index, message in enumerate(self.messages):
            if len(message_text(message)) > limits.max_message_chars:
                raise ValueError(
                    f"messages[{index}]: content exceeds {limits.max_message_chars} characters"
                )

    def _check_generation(self, limits: RequestLimits) -> None:
        budget = self.requested_max_tokens
        if budget is not None and budget > limits.max_tokens:
            raise ValueError(f"max_tokens must be at most {limits.max_tokens}")
        if self.n > limits.max_n:
            raise ValueError(f"n must be at most {limits.max_n}")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only allowed when stream is true")
        validate_stop(self.stop, limits)
        validate_logit_bias(self.logit_bias, limits)

    def _check_tools(self, limits: RequestLimits) -> None:
        tools = self.tools or []
        if len(tools) > limits.max_tools:
            raise ValueError(f"tools: at most {limits.max_tools} tools are allowed")
        names = [tool.function.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError("tools: function names must be unique")
        for tool in tools:
            size = len(json.dumps(tool.function.parameters or {}))
            if size > limits.max_tool_schema_chars:
                raise ValueError(
                    f"tools: schema for '{tool.function.name}' exceeds "
                    f"{limits.max_tool_schema_chars} characters"
                )
        choice = self.tool_choice
        if choice == "required" and not tools:
            raise ValueError("tool_choice 'required' needs at least one tool")
        if isinstance(choice, NamedToolChoice) and choice.function.name not in names:
            raise ValueError(f"tool_choice names unknown function '{choice.function.name}'")


class ToolCallFunction(ResponseModel):
    """The function name and JSON arguments of a returned tool call."""

    name: str
    arguments: str


class ToolCall(ResponseModel):
    """A tool call returned to the client. Modelyard never executes it."""

    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatCompletionMessage(ResponseModel):
    """The assistant message in a completion. ``parsed`` holds structured output locally only."""

    role: Literal["assistant"] = "assistant"
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[ToolCall] | None = None
    parsed: Any = Field(default=None, exclude=True)


class Choice(ResponseModel):
    """One completion choice."""

    index: int
    message: ChatCompletionMessage
    finish_reason: FinishReason | None = None
    logprobs: Any = None


class ChatCompletion(ResponseModel):
    """Response body for a non-streaming chat completion."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage | None = None
    system_fingerprint: str | None = None


class ToolCallFunctionDelta(ResponseModel):
    """Incremental function data in a streamed tool call."""

    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(ResponseModel):
    """Incremental tool call in a stream."""

    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: ToolCallFunctionDelta | None = None


class ChoiceDelta(ResponseModel):
    """Incremental message content in a stream."""

    role: Literal["assistant"] | None = None
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChunkChoice(ResponseModel):
    """One choice in a streamed chunk."""

    index: int
    delta: ChoiceDelta
    finish_reason: FinishReason | None = None
    logprobs: Any = None


class ChatCompletionChunk(ResponseModel):
    """One server-sent event of a streaming chat completion."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
    system_fingerprint: str | None = None
