"""Compile JSON Schema (including Pydantic-generated schemas) into llama.cpp GBNF grammars."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from modelyard.exceptions import UnsupportedFeatureError
from modelyard.schemas.chat import JsonObjectFormat, JsonSchemaFormat, ResponseFormat

__all__ = [
    "GrammarBuilder",
    "output_instruction",
    "response_schema",
    "schema_to_grammar",
]

_PRIMITIVES: Final[Mapping[str, str]] = {
    "ws": "[ \\t\\n]{0,20}",
    "char": '[^"\\\\\\x7F\\x00-\\x1F] | "\\\\" ( ["\\\\/bfnrt] | "u" [0-9a-fA-F]{4} )',
    "string": '"\\"" char* "\\""',
    "integer": '"-"? ( "0" | [1-9] [0-9]{0,15} )',
    "number": 'integer ( "." [0-9]{1,16} )? ( [eE] [-+]? [0-9]{1,3} )?',
    "boolean": '"true" | "false"',
    "null": '"null"',
    "value": "object | array | string | number | boolean | null",
    "object": '"{" ws ( string ws ":" ws value ws ( "," ws string ws ":" ws value ws )* )? "}"',
    "array": '"[" ws ( value ws ( "," ws value ws )* )? "]"',
}
_DEPENDENCIES: Final[Mapping[str, tuple[str, ...]]] = {
    "string": ("char",),
    "number": ("integer",),
    "value": ("object", "array", "string", "number", "boolean", "null"),
    "object": ("ws", "string", "value"),
    "array": ("ws", "value"),
}
_TYPE_RULES: Final[Mapping[str, str]] = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "null": "null",
}
_REF_PREFIXES: Final = ("#/$defs/", "#/definitions/")
_MAX_REPEAT: Final = 64
_MAX_STRING_LENGTH: Final = 4096


def _literal(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    )
    escaped = re.sub(r"[\x00-\x1f\x7f]", lambda match: f"\\x{ord(match.group(0)):02x}", escaped)
    return f'"{escaped}"'


def _json_literal(value: Any) -> str:
    return _literal(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _unsupported(message: str) -> UnsupportedFeatureError:
    return UnsupportedFeatureError(f"Unsupported JSON schema: {message}", param="response_format")


class GrammarBuilder:
    """Accumulate GBNF rules for one or more JSON schemas and render a grammar."""

    def __init__(self, *, max_rules: int = 2000, max_depth: int = 24):
        self._rules: dict[str, str] = {}
        self._max_rules = max_rules
        self._max_depth = max_depth
        self._refs: dict[str, str] = {}
        self._definitions: Mapping[str, Any] = {}
        self._counter = 0

    def primitive(self, name: str) -> str:
        """Ensure a built-in JSON rule (and its dependencies) exists and return its name."""
        if name not in self._rules:
            self._rules[name] = _PRIMITIVES[name]
            for dependency in _DEPENDENCIES.get(name, ()):
                self.primitive(dependency)
        return name

    def add_rule(self, hint: str, body: str) -> str:
        """Add a rule with a unique name derived from ``hint``."""
        if len(self._rules) >= self._max_rules:
            raise _unsupported("schema is too large")
        self._counter += 1
        name = f"{re.sub(r'[^a-z0-9]+', '-', hint.lower()).strip('-')[:40] or 'r'}-{self._counter}"
        self._rules[name] = body
        return name

    def add_schema(self, schema: Mapping[str, Any], hint: str = "schema") -> str:
        """Compile ``schema`` and return the name of its rule."""
        if not isinstance(schema, Mapping):
            raise _unsupported("schema must be an object")
        definitions = {**schema.get("definitions", {}), **schema.get("$defs", {})}
        previous = self._definitions
        self._definitions = {**previous, **definitions}
        try:
            return self.add_rule(hint, self._compile(schema, hint, 0))
        finally:
            self._definitions = previous

    def render(self, root: str) -> str:
        """Render the grammar with ``root`` as its start expression."""
        lines = [f"root ::= {root}"]
        lines += [f"{name} ::= {body}" for name, body in self._rules.items()]
        return "\n".join(lines) + "\n"

    def _compile(self, schema: Any, hint: str, depth: int) -> str:
        if depth > self._max_depth:
            raise _unsupported(f"nesting deeper than {self._max_depth} levels")
        if schema is True or schema == {}:
            return self.primitive("value")
        if not isinstance(schema, Mapping):
            raise _unsupported("subschemas must be objects")
        if "$ref" in schema:
            return self._reference(str(schema["$ref"]), depth)
        if "const" in schema:
            return _json_literal(schema["const"])
        if "enum" in schema:
            return self._enum(schema["enum"])
        for keyword in ("anyOf", "oneOf"):
            if keyword in schema:
                return self._alternatives(schema[keyword], hint, depth)
        if "allOf" in schema:
            return self._all_of(schema["allOf"], hint, depth)
        return self._typed(schema, hint, depth)

    def _reference(self, ref: str, depth: int) -> str:
        if ref in self._refs:
            return self._refs[ref]
        prefix = next((p for p in _REF_PREFIXES if ref.startswith(p)), None)
        target = self._definitions.get(ref[len(prefix) :]) if prefix else None
        if target is None:
            raise _unsupported(f"unresolvable $ref '{ref}'")
        name = self.add_rule(ref.rsplit("/", 1)[-1], "null")
        self._refs[ref] = name
        self._rules[name] = self._compile(target, name, depth + 1)
        return name

    def _enum(self, values: Any) -> str:
        if not isinstance(values, list) or not values:
            raise _unsupported("enum must be a non-empty list")
        return "( " + " | ".join(_json_literal(value) for value in values) + " )"

    def _alternatives(self, options: Any, hint: str, depth: int) -> str:
        if not isinstance(options, list) or not options:
            raise _unsupported("anyOf/oneOf must be a non-empty list")
        rules = [
            self.add_rule(f"{hint}-{index}", self._compile(option, hint, depth + 1))
            for index, option in enumerate(options)
        ]
        return "( " + " | ".join(rules) + " )"

    def _all_of(self, parts: Any, hint: str, depth: int) -> str:
        if not isinstance(parts, list) or len(parts) != 1:
            raise _unsupported("allOf is only supported with a single subschema")
        return self._compile(parts[0], hint, depth + 1)

    def _typed(self, schema: Mapping[str, Any], hint: str, depth: int) -> str:
        declared = schema.get("type")
        if declared is None:
            declared = "object" if "properties" in schema else None
        if declared is None:
            return self.primitive("value")
        if isinstance(declared, list):
            variants = [self._typed({**schema, "type": item}, hint, depth) for item in declared]
            return "( " + " | ".join(variants) + " )"
        if declared == "object":
            return self._object(schema, hint, depth)
        if declared == "array":
            return self._array(schema, hint, depth)
        if declared == "string":
            return self._string(schema)
        if declared in _TYPE_RULES:
            return self.primitive(_TYPE_RULES[declared])
        raise _unsupported(f"unknown type '{declared}'")

    def _string(self, schema: Mapping[str, Any]) -> str:
        minimum = int(schema.get("minLength", 0))
        maximum = schema.get("maxLength")
        if minimum == 0 and maximum is None:
            return self.primitive("string")
        self.primitive("char")
        upper = "" if maximum is None else str(min(int(maximum), _MAX_STRING_LENGTH))
        if upper and int(upper) < minimum:
            raise _unsupported("maxLength is smaller than minLength")
        return f'"\\"" char{{{min(minimum, _MAX_STRING_LENGTH)},{upper}}} "\\""'

    def _array(self, schema: Mapping[str, Any], hint: str, depth: int) -> str:
        self.primitive("ws")
        items = schema.get("items", True)
        item = self.add_rule(f"{hint}-item", self._compile(items, f"{hint}-item", depth + 1))
        minimum = int(schema.get("minItems", 0))
        raw_maximum = schema.get("maxItems")
        maximum = None if raw_maximum is None or int(raw_maximum) > _MAX_REPEAT else int(raw_maximum)
        if minimum > _MAX_REPEAT or (maximum is not None and maximum < minimum):
            raise _unsupported("invalid or too large minItems/maxItems")
        tail = f'( ws "," ws {item} )'
        if maximum == 0:
            body = ""
        elif minimum == 0:
            repeat = "*" if maximum is None else f"{{0,{maximum - 1}}}"
            body = f"( {item} {tail}{repeat} )?"
        else:
            upper = "" if maximum is None else str(maximum - 1)
            body = f"{item} {tail}{{{minimum - 1},{upper}}}"
        return f'"[" ws {body} ws "]"'

    def _object(self, schema: Mapping[str, Any], hint: str, depth: int) -> str:
        properties = schema.get("properties")
        if not properties:
            return self.primitive("object")
        if not isinstance(properties, Mapping):
            raise _unsupported("properties must be an object")
        self.primitive("ws")
        required = set(schema.get("required", []))
        pairs: dict[str, str] = {}
        for key, subschema in properties.items():
            value = self.add_rule(f"{hint}-{key}", self._compile(subschema, f"{hint}-{key}", depth + 1))
            pairs[key] = f'{_json_literal(str(key))} ws ":" ws {value}'
        mandatory = [pairs[key] for key in properties if key in required]
        optional = [pairs[key] for key in properties if key not in required]
        return f'"{{" ws {self._members(mandatory, optional, hint)} ws "}}"'

    def _members(self, mandatory: Sequence[str], optional: Sequence[str], hint: str) -> str:
        separator = ' ws "," ws '
        if mandatory:
            head = separator.join(mandatory)
            tail = " ".join(f'( ws "," ws {pair} )?' for pair in optional)
            return f"{head} {tail}".strip()
        if not optional:
            return ""
        suffixes: list[str] = []
        for index in range(len(optional)):
            later = " ".join(f'( ws "," ws {pair} )?' for pair in optional[index + 1 :])
            suffixes.append(f"{optional[index]} {later}".strip())
        return "( " + " | ".join(self.add_rule(f"{hint}-opt", body) for body in suffixes) + " )?"


def schema_to_grammar(schema: Mapping[str, Any]) -> str:
    """Return a GBNF grammar whose language is JSON documents valid for ``schema``.

    Raises:
        UnsupportedFeatureError: If the schema uses unsupported constructs or is too large.
    """
    builder = GrammarBuilder()
    root = builder.add_schema(schema)
    return builder.render(root)


def response_schema(response_format: ResponseFormat | None) -> Mapping[str, Any] | None:
    """Return the JSON schema the answer must satisfy, or None for free text."""
    if isinstance(response_format, JsonSchemaFormat):
        return response_format.json_schema.schema_ or {"type": "object"}
    if isinstance(response_format, JsonObjectFormat):
        return {"type": "object"}
    return None


def output_instruction(response_format: ResponseFormat | None) -> str | None:
    """Return a system instruction describing the required output format, if any."""
    if isinstance(response_format, JsonSchemaFormat):
        schema = json.dumps(response_format.json_schema.schema_ or {"type": "object"})
        return f"Respond only with a JSON value that matches this JSON schema:\n{schema}"
    if isinstance(response_format, JsonObjectFormat):
        return "Respond only with a single valid JSON object."
    return None
