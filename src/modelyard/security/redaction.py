"""Redaction of secrets from text, structured data and log records."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any, Final

__all__ = [
    "REDACTED",
    "RedactingFilter",
    "is_sensitive_key",
    "redact_mapping",
    "redact_text",
]

REDACTED: Final = "[REDACTED]"

_TOKEN_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bmdy_[0-9a-f]{12}_[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)

_BEARER_PATTERN: Final = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/\-]+=*")

_KEY_VALUE_PATTERN: Final = re.compile(
    r"(?i)(\b(?:api[_-]?key|x-api-key|authorization|password|passwd|secret|client_secret"
    r"|access_token|refresh_token|id_token|token)\b[\"']?\s*[:=]\s*[\"']?)([^\s\"',;&}]+)"
)

_URL_CREDENTIALS_PATTERN: Final = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/\s:@]+:[^/\s@]+@")

_SENSITIVE_KEY_PATTERN: Final = re.compile(
    r"(?i)^(authorization|proxy-authorization|cookie|set-cookie|x-api-key|api[_-]?key|apikey"
    r"|password|passwd|secret|token|.*[_-](key|secret|token|password))$"
)

_MAX_DEPTH: Final = 32


def is_sensitive_key(name: str) -> bool:
    """Return True when a mapping key name usually holds a credential."""
    return bool(_SENSITIVE_KEY_PATTERN.match(name))


def redact_text(text: str) -> str:
    """Replace anything that looks like a credential in ``text`` with a marker."""
    redacted = _URL_CREDENTIALS_PATTERN.sub(rf"\1{REDACTED}@", text)
    redacted = _BEARER_PATTERN.sub(rf"\1 {REDACTED}", redacted)
    redacted = _KEY_VALUE_PATTERN.sub(rf"\1{REDACTED}", redacted)
    for pattern in _TOKEN_PATTERNS:
        redacted = pattern.sub(REDACTED, redacted)
    return redacted


def redact_mapping(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redact sensitive keys and credential-like strings in nested data."""
    if _depth > _MAX_DEPTH:
        return REDACTED
    if isinstance(value, Mapping):
        return {
            key: REDACTED
            if isinstance(key, str) and is_sensitive_key(key) and item is not None
            else redact_mapping(item, _depth=_depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_mapping(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials from messages, arguments and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_text(record.getMessage())
        record.args = None
        if record.exc_info is not None:
            formatter = logging.Formatter()
            record.exc_text = redact_text(formatter.formatException(record.exc_info))
            record.exc_info = None
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info)
        return True
