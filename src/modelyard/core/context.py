"""Context-window management: token budgeting and truncation strategies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from modelyard.core.templates import TemplateMessage
from modelyard.exceptions import ContextLengthExceededError

__all__ = ["FittedPrompt", "TruncationStrategy", "fit_prompt", "resolve_max_tokens"]

TruncationStrategy = Literal["error", "drop_oldest"]
Renderer = Callable[[Sequence[TemplateMessage]], list[int]]


@dataclass(frozen=True, slots=True)
class FittedPrompt:
    """A prompt that fits the context window together with its completion budget."""

    tokens: list[int]
    max_tokens: int
    dropped_messages: int


def resolve_max_tokens(
    prompt_tokens: int, requested: int | None, context_size: int, ceiling: int
) -> int:
    """Return the completion budget, or raise if the prompt leaves no room for it.

    Raises:
        ContextLengthExceededError: If ``prompt_tokens + requested`` exceeds the window.
    """
    available = context_size - prompt_tokens
    needed = requested if requested is not None else 1
    if available < needed:
        raise ContextLengthExceededError(
            f"This model's maximum context length is {context_size} tokens; the prompt uses "
            f"{prompt_tokens} tokens and {needed} completion tokens were requested.",
            param="messages",
        )
    return requested if requested is not None else min(ceiling, available)


def _oldest_removable(messages: Sequence[TemplateMessage]) -> int | None:
    for index, message in enumerate(messages[:-1]):
        if message.role != "system":
            return index
    return None


def fit_prompt(
    messages: Sequence[TemplateMessage],
    render: Renderer,
    *,
    context_size: int,
    requested_max_tokens: int | None,
    ceiling: int,
    strategy: TruncationStrategy,
) -> FittedPrompt:
    """Render ``messages`` and make them fit, dropping the oldest turns if allowed.

    System messages and the final message are never dropped.

    Raises:
        ContextLengthExceededError: If the prompt cannot be made to fit.
    """
    current = list(messages)
    dropped = 0
    needed = requested_max_tokens if requested_max_tokens is not None else 1
    while True:
        tokens = render(current)
        if len(tokens) + needed <= context_size or strategy == "error":
            budget = resolve_max_tokens(len(tokens), requested_max_tokens, context_size, ceiling)
            return FittedPrompt(tokens=tokens, max_tokens=budget, dropped_messages=dropped)
        index = _oldest_removable(current)
        if index is None:
            resolve_max_tokens(len(tokens), requested_max_tokens, context_size, ceiling)
        else:
            del current[index]
            dropped += 1
