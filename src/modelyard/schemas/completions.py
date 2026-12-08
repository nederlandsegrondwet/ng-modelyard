"""OpenAI-compatible legacy text completion schemas."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationInfo, model_validator

from modelyard.schemas.common import (
    ModelId,
    ResponseModel,
    StopSequences,
    StreamOptions,
    StrictModel,
    Usage,
    limits_from,
    validate_logit_bias,
    validate_stop,
)

__all__ = [
    "Completion",
    "CompletionChoice",
    "CompletionRequest",
]


class CompletionRequest(StrictModel):
    """Request body for ``POST /v1/completions``."""

    model: ModelId
    prompt: str | list[Annotated[str, Field(min_length=0)]]
    max_tokens: int = Field(default=16, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    logprobs: int | None = Field(default=None, ge=0, le=5)
    echo: bool = False
    stop: StopSequences = None
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    logit_bias: dict[str, int] | None = None
    seed: int | None = None
    suffix: str | None = Field(default=None, max_length=10_000)
    user: str | None = Field(default=None, max_length=256)

    @property
    def prompts(self) -> list[str]:
        """The prompt as a list."""
        return [self.prompt] if isinstance(self.prompt, str) else list(self.prompt)

    @model_validator(mode="after")
    def _apply_limits(self, info: ValidationInfo) -> Self:
        limits = limits_from(info)
        prompts = self.prompts
        if not prompts:
            raise ValueError("prompt must not be an empty list")
        if len(prompts) > limits.max_prompts:
            raise ValueError(f"at most {limits.max_prompts} prompts are allowed")
        if any(len(prompt) > limits.max_prompt_chars for prompt in prompts):
            raise ValueError(f"each prompt must be at most {limits.max_prompt_chars} characters")
        if self.max_tokens > limits.max_tokens:
            raise ValueError(f"max_tokens must be at most {limits.max_tokens}")
        if self.n > limits.max_n:
            raise ValueError(f"n must be at most {limits.max_n}")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only allowed when stream is true")
        validate_stop(self.stop, limits)
        validate_logit_bias(self.logit_bias, limits)
        return self


class CompletionChoice(ResponseModel):
    """One text completion choice."""

    text: str
    index: int
    logprobs: Any = None
    finish_reason: Literal["stop", "length", "content_filter"] | None = None


class Completion(ResponseModel):
    """Response body (and stream chunk) for a text completion."""

    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None
    system_fingerprint: str | None = None
