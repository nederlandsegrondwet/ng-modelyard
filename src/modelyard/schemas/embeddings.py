"""OpenAI-compatible embedding schemas."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, ValidationInfo, field_validator, model_validator

from modelyard.schemas.common import ModelId, ResponseModel, StrictModel, limits_from

__all__ = [
    "CreateEmbeddingResponse",
    "Embedding",
    "EmbeddingRequest",
    "EmbeddingUsage",
]


class EmbeddingRequest(StrictModel):
    """Request body for ``POST /v1/embeddings``."""

    model: ModelId
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = Field(default=None, ge=1, le=16_384)
    user: str | None = Field(default=None, max_length=256)

    @field_validator("input", mode="before")
    @classmethod
    def _reject_token_arrays(cls, value: object) -> object:
        if isinstance(value, list) and any(not isinstance(item, str) for item in value):
            raise ValueError(
                "input must be a string or a list of strings; token arrays are not supported"
            )
        return value

    @property
    def inputs(self) -> list[str]:
        """The input as a list."""
        return [self.input] if isinstance(self.input, str) else list(self.input)

    @model_validator(mode="after")
    def _apply_limits(self, info: ValidationInfo) -> Self:
        limits = limits_from(info)
        inputs = self.inputs
        if not inputs:
            raise ValueError("input must not be empty")
        if len(inputs) > limits.max_embedding_inputs:
            raise ValueError(f"at most {limits.max_embedding_inputs} inputs are allowed")
        for index, item in enumerate(inputs):
            if not item:
                raise ValueError(f"input[{index}] must not be empty")
            if len(item) > limits.max_embedding_input_chars:
                raise ValueError(
                    f"input[{index}] exceeds {limits.max_embedding_input_chars} characters"
                )
        return self


class Embedding(ResponseModel):
    """One embedding vector (or base64 string of little-endian float32)."""

    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float] | str


class EmbeddingUsage(ResponseModel):
    """Token usage for an embedding request."""

    prompt_tokens: int = 0
    total_tokens: int = 0


class CreateEmbeddingResponse(ResponseModel):
    """Response body for ``POST /v1/embeddings``."""

    object: Literal["list"] = "list"
    data: list[Embedding]
    model: str
    usage: EmbeddingUsage
