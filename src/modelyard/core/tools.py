"""Model-agnostic tool calling for local models.

Tools are described in a system message, output is constrained by a grammar, and the result is
parsed into OpenAI ``tool_calls``. Modelyard never executes tools; it only returns the calls.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Final, Literal

from modelyard.core.grammar import GrammarBuilder
from modelyard.core.templates import TemplateMessage
from modelyard.exceptions import UnsupportedFeatureError
from modelyard.schemas.chat import (
    AssistantMessage,
    ChatMessage,
    ImageContentPart,
    NamedToolChoice,
    ToolCall,
    ToolCallFunction,
    ToolChoice,
    ToolDefinition,
    ToolMessage,
    UserMessage,
    message_text,
)

__all__ = [
    "ParsedToolOutput",
    "ToolPlan",
    "parse_tool_output",
    "plan_tools",
    "to_template_messages",
    "tool_grammar",
]

_KEY: Final = "tool_calls"
_FREE_TEXT_RULE: Final = '[^{ \\t\\n\\x00] [^\\x00]*'


@dataclass(frozen=True, slots=True)
class ToolPlan:
    """How tools apply to one request."""

    tools: tuple[ToolDefinition, ...] = ()
    mode: Literal["none", "auto", "required"] = "none"
    forced: str | None = None
    parallel: bool = True

    @property
    def active(self) -> bool:
        """True when the model may or must call tools."""
        return bool(self.tools) and self.mode != "none"

    @property
    def allowed(self) -> tuple[ToolDefinition, ...]:
        """Tools the model may call under the current choice."""
        if self.forced is None:
            return self.tools
        return tuple(tool for tool in self.tools if tool.function.name == self.forced)


@dataclass(frozen=True, slots=True)
class ParsedToolOutput:
    """Model output split into text content and tool calls."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


def plan_tools(
    tools: Sequence[ToolDefinition] | None,
    choice: ToolChoice | None,
    parallel: bool | None,
) -> ToolPlan:
    """Normalize ``tools``/``tool_choice``/``parallel_tool_calls`` into a :class:`ToolPlan`."""
    if not tools:
        return ToolPlan()
    if isinstance(choice, NamedToolChoice):
        return ToolPlan(tuple(tools), "required", choice.function.name, parallel is not False)
    return ToolPlan(tuple(tools), choice or "auto", None, parallel is not False)


def _instructions(plan: ToolPlan) -> str:
    catalog = [
        {
            "name": tool.function.name,
            "description": tool.function.description or "",
            "parameters": tool.function.parameters or {"type": "object", "properties": {}},
        }
        for tool in plan.allowed
    ]
    lines = [
        "You can call the functions listed below. To call functions, reply with ONLY a JSON "
        'object of the form {"tool_calls": [{"name": "<function name>", "arguments": '
        "{<arguments>}}]} and nothing else. The caller runs the functions and sends results back.",
    ]
    if plan.forced is not None:
        lines.append(f'You must call the function "{plan.forced}" now.')
    elif plan.mode == "required":
        lines.append("You must call at least one function now.")
    else:
        lines.append("If no function is needed, answer normally in plain text.")
    if not plan.parallel:
        lines.append("Call at most one function per reply.")
    lines.append("Functions:\n" + json.dumps(catalog, ensure_ascii=False))
    return "\n".join(lines)


def _assistant_text(message: AssistantMessage) -> str:
    text = message_text(message)
    if not message.tool_calls:
        return text
    calls = []
    for call in message.tool_calls:
        try:
            arguments: Any = json.loads(call.function.arguments)
        except json.JSONDecodeError:
            arguments = call.function.arguments
        calls.append({"name": call.function.name, "arguments": arguments})
    payload = json.dumps({_KEY: calls}, ensure_ascii=False)
    return f"{text}\n{payload}".strip()


def _convert(message: ChatMessage) -> TemplateMessage:
    if isinstance(message, UserMessage) and not isinstance(message.content, str):
        if any(isinstance(part, ImageContentPart) for part in message.content):
            raise UnsupportedFeatureError("Local models do not accept image inputs.", param="messages")
    if isinstance(message, AssistantMessage):
        return TemplateMessage("assistant", _assistant_text(message))
    if isinstance(message, ToolMessage):
        return TemplateMessage(
            "user", f"Result of function call {message.tool_call_id}:\n{message_text(message)}"
        )
    role = "system" if message.role in ("system", "developer") else "user"
    return TemplateMessage(role, message_text(message))


def to_template_messages(
    messages: Sequence[ChatMessage], plan: ToolPlan, extra_system: str | None = None
) -> list[TemplateMessage]:
    """Convert request messages for templating, prepending tool and output instructions."""
    preamble = [text for text in (_instructions(plan) if plan.active else None, extra_system) if text]
    converted = [_convert(message) for message in messages]
    if not preamble:
        return converted
    return [TemplateMessage("system", "\n\n".join(preamble)), *converted]


def tool_grammar(plan: ToolPlan, answer_schema: Mapping[str, Any] | None = None) -> str | None:
    """Return a grammar forcing well-formed tool calls, or in auto mode a normal answer.

    Args:
        plan: The tool plan.
        answer_schema: JSON schema for the non-tool answer; free text when None.
    """
    if not plan.active:
        return None
    builder = GrammarBuilder()
    builder.primitive("ws")
    calls = []
    for tool in plan.allowed:
        schema = tool.function.parameters or {"type": "object", "properties": {}}
        arguments = builder.add_schema(schema, f"{tool.function.name}-args")
        name = json.dumps(tool.function.name)
        calls.append(
            builder.add_rule(
                f"call-{tool.function.name}",
                f'"{{" ws "\\"name\\"" ws ":" ws {json.dumps(name)} ws "," ws '
                f'"\\"arguments\\"" ws ":" ws {arguments} ws "}}"',
            )
        )
    call = builder.add_rule("call", " | ".join(calls))
    repeat = f'( ws "," ws {call} )*' if plan.parallel else ""
    envelope = builder.add_rule(
        "tool-calls", f'"{{" ws "\\"{_KEY}\\"" ws ":" ws "[" ws {call} {repeat} ws "]" ws "}}"'
    )
    if plan.mode == "required":
        return builder.render(envelope)
    if answer_schema is not None:
        other = builder.add_schema(answer_schema, "answer")
    else:
        other = builder.add_rule("answer", _FREE_TEXT_RULE)
    return builder.render(f"{envelope} | {other}")


def _call_from(item: Any, names: set[str]) -> ToolCall | None:
    if not isinstance(item, dict) or item.get("name") not in names:
        return None
    arguments = item.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return ToolCall(
        id=f"call_{secrets.token_urlsafe(12)}",
        function=ToolCallFunction(name=item["name"], arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def parse_tool_output(text: str, plan: ToolPlan) -> ParsedToolOutput:
    """Extract tool calls from model output; anything else is returned as plain content."""
    stripped = text.strip()
    if not plan.active or not stripped.startswith("{"):
        return ParsedToolOutput(content=text)
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return ParsedToolOutput(content=text)
    items = payload.get(_KEY) if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        return ParsedToolOutput(content=text)
    names = {tool.function.name for tool in plan.allowed}
    calls = [_call_from(item, names) for item in items]
    if any(call is None for call in calls):
        return ParsedToolOutput(content=text)
    return ParsedToolOutput(content=None, tool_calls=[call for call in calls if call is not None])
