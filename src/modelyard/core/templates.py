"""Chat prompt formatting: GGUF-embedded Jinja templates first, built-in templates as fallback.

Templates are rendered in a sandbox with every message body replaced by a random marker, so the
output can be split into trusted scaffolding and untrusted content. Untrusted content is later
tokenized without special-token parsing, which prevents role spoofing via strings such as
``<|im_start|>system``.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from typing import Final, NoReturn

import jinja2
import structlog
from jinja2.sandbox import ImmutableSandboxedEnvironment

from modelyard.core.engine import PromptSegment
from modelyard.exceptions import UnsupportedFeatureError
from modelyard.models.gguf import ModelMetadata

__all__ = [
    "BUILTIN_TEMPLATES",
    "ChatTemplate",
    "TemplateMessage",
    "render_chat",
    "select_template",
]

_LOG = structlog.get_logger(__name__)
_MAX_TEMPLATE_CHARS: Final = 64 * 1024
_MAX_RENDERED_CHARS: Final = 1024 * 1024
_KNOWN_STOPS: Final = ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<|end|>", "</s>")


@dataclass(frozen=True, slots=True)
class TemplateMessage:
    """A message reduced to role and text, ready for a chat template."""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ChatTemplate:
    """A Jinja chat template with its stop sequences.

    Args:
        name: Identifier (``gguf`` for templates embedded in the model file).
        source: Jinja source using ``messages`` and ``add_generation_prompt``.
        stop: Extra stop sequences that end an assistant turn.
        fold_system: Merge system messages into the first user turn before rendering.
    """

    name: str
    source: str
    stop: tuple[str, ...]
    fold_system: bool = False


BUILTIN_TEMPLATES: Final[dict[str, ChatTemplate]] = {
    "chatml": ChatTemplate(
        "chatml",
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        ("<|im_end|>",),
    ),
    "llama3": ChatTemplate(
        "llama3",
        "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n"
        "{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}"
        "<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}",
        ("<|eot_id|>", "<|eom_id|>"),
    ),
    "llama2": ChatTemplate(
        "llama2",
        "{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]"
        "{% else %} {{ m.content }} </s>{% endif %}{% endfor %}",
        ("</s>",),
        fold_system=True,
    ),
    "mistral": ChatTemplate(
        "mistral",
        "{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }}[/INST]"
        "{% else %}{{ m.content }}</s>{% endif %}{% endfor %}",
        ("</s>",),
        fold_system=True,
    ),
    "gemma": ChatTemplate(
        "gemma",
        "{% for m in messages %}<start_of_turn>{{ 'model' if m.role == 'assistant' else 'user' }}"
        "\n{{ m.content }}<end_of_turn>\n{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}",
        ("<end_of_turn>",),
        fold_system=True,
    ),
    "phi3": ChatTemplate(
        "phi3",
        "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}<|end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\n{% endif %}",
        ("<|end|>",),
    ),
}

_ARCHITECTURE_HINTS: Final = (
    ("llama-3", "llama3"),
    ("llama3", "llama3"),
    ("llama-2", "llama2"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("gemma", "gemma"),
    ("phi3", "phi3"),
    ("phi-3", "phi3"),
    ("qwen", "chatml"),
)


class _TemplateRenderError(Exception):
    pass


def _raise_exception(message: str) -> NoReturn:
    raise _TemplateRenderError(message)


def _strftime_now(fmt: str) -> str:
    return datetime.now(UTC).strftime(fmt)


@lru_cache(maxsize=32)
def _compile(source: str) -> jinja2.Template:
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
        extensions=["jinja2.ext.loopcontrols"],
    )
    environment.globals["raise_exception"] = _raise_exception
    environment.globals["strftime_now"] = _strftime_now
    return environment.from_string(source)


def _guess_builtin(metadata: ModelMetadata) -> ChatTemplate:
    haystack = f"{metadata.architecture or ''} {metadata.name or ''}".lower()
    for hint, name in _ARCHITECTURE_HINTS:
        if hint in haystack:
            return BUILTIN_TEMPLATES[name]
    if metadata.architecture == "llama":
        return BUILTIN_TEMPLATES["llama3"]
    return BUILTIN_TEMPLATES["chatml"]


def select_template(metadata: ModelMetadata, override: str | None = None) -> ChatTemplate:
    """Pick the template for a model: explicit override, then GGUF metadata, then a guess.

    Raises:
        UnsupportedFeatureError: If ``override`` names an unknown built-in template.
    """
    if override is not None:
        if override not in BUILTIN_TEMPLATES:
            raise UnsupportedFeatureError(
                f"Unknown chat format '{override}'. Choose one of: {', '.join(BUILTIN_TEMPLATES)}."
            )
        return BUILTIN_TEMPLATES[override]
    source = metadata.chat_template
    if source and len(source) <= _MAX_TEMPLATE_CHARS:
        stops = tuple(stop for stop in _KNOWN_STOPS if stop in source)
        return ChatTemplate("gguf", source, stops)
    return _guess_builtin(metadata)


def _merge_roles(messages: Sequence[TemplateMessage]) -> list[TemplateMessage]:
    merged: list[TemplateMessage] = []
    for message in messages:
        if merged and merged[-1].role == message.role:
            merged[-1] = replace(merged[-1], content=f"{merged[-1].content}\n\n{message.content}")
        else:
            merged.append(message)
    return merged


def _fold_system(messages: Sequence[TemplateMessage]) -> list[TemplateMessage]:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    rest = [m for m in messages if m.role != "system"]
    if not system:
        return list(rest)
    if rest and rest[0].role == "user":
        return [replace(rest[0], content=f"{system}\n\n{rest[0].content}"), *rest[1:]]
    return [TemplateMessage("user", system), *rest]


def _render_segments(
    template: ChatTemplate, messages: Sequence[TemplateMessage], eos_token: str
) -> list[PromptSegment]:
    prepared = _merge_roles(_fold_system(messages) if template.fold_system else messages)
    nonce = secrets.token_hex(8)
    markers = [f"{nonce}:{index}" for index in range(len(prepared))]
    try:
        rendered = _compile(template.source).render(
            messages=[{"role": m.role, "content": marker} for m, marker in zip(prepared, markers, strict=True)],
            add_generation_prompt=True,
            bos_token="",
            eos_token=eos_token,
            tools=None,
        )
    except (jinja2.TemplateError, _TemplateRenderError, TypeError, ValueError) as error:
        raise _TemplateRenderError(str(error)) from error
    if len(rendered) > _MAX_RENDERED_CHARS:
        raise _TemplateRenderError("rendered template is too large")
    return _split(rendered, markers, prepared)


def _split(
    rendered: str, markers: Sequence[str], messages: Sequence[TemplateMessage]
) -> list[PromptSegment]:
    if not markers:
        return [PromptSegment(rendered, trusted=True)] if rendered else []
    if any(rendered.count(marker) != 1 for marker in markers):
        raise _TemplateRenderError("template altered or duplicated message content")
    lookup = dict(zip(markers, messages, strict=True))
    pattern = "(" + "|".join(re.escape(marker) for marker in markers) + ")"
    segments: list[PromptSegment] = []
    for piece in re.split(pattern, rendered):
        if piece in lookup:
            segments.append(PromptSegment(lookup[piece].content, trusted=False))
        elif piece:
            segments.append(PromptSegment(piece, trusted=True))
    return segments


def render_chat(
    template: ChatTemplate,
    messages: Sequence[TemplateMessage],
    *,
    metadata: ModelMetadata,
    eos_token: str = "",
) -> tuple[list[PromptSegment], ChatTemplate]:
    """Render ``messages`` into prompt segments, falling back to safer templates on failure.

    Returns:
        The segments and the template that was actually used (its stop sequences apply).
    """
    candidates = [template]
    if template.name == "gguf":
        candidates += [replace(template, fold_system=True), _guess_builtin(metadata)]
    elif template.name != "chatml":
        candidates.append(BUILTIN_TEMPLATES["chatml"])
    last_error = ""
    for candidate in candidates:
        try:
            return _render_segments(candidate, messages, eos_token), candidate
        except _TemplateRenderError as error:
            last_error = str(error)
            _LOG.warning("chat_template_fallback", template=candidate.name, reason=last_error[:200])
    raise UnsupportedFeatureError(f"Could not format the conversation for this model: {last_error}")
