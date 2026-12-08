"""Pydantic schemas mirroring the OpenAI API request and response shapes."""

from modelyard.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatMessage,
    ToolCall,
    ToolDefinition,
)
from modelyard.schemas.common import RequestLimits, Usage
from modelyard.schemas.completions import Completion, CompletionRequest
from modelyard.schemas.embeddings import CreateEmbeddingResponse, Embedding, EmbeddingRequest
from modelyard.schemas.errors import ErrorDetail, ErrorResponse
from modelyard.schemas.models import Model, ModelList

__all__ = [
    "ChatCompletion",
    "ChatCompletionChunk",
    "ChatCompletionMessage",
    "ChatCompletionRequest",
    "ChatMessage",
    "Completion",
    "CompletionRequest",
    "CreateEmbeddingResponse",
    "Embedding",
    "EmbeddingRequest",
    "ErrorDetail",
    "ErrorResponse",
    "Model",
    "ModelList",
    "RequestLimits",
    "ToolCall",
    "ToolDefinition",
    "Usage",
]
