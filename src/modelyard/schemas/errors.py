"""OpenAI-compatible error bodies and conversions from exceptions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import pydantic

from modelyard.exceptions import ModelyardError
from modelyard.schemas.common import ResponseModel
from modelyard.security.redaction import redact_text

__all__ = [
    "ErrorDetail",
    "ErrorResponse",
    "error_from_exception",
    "error_from_validation",
    "format_location",
]

_MAX_REPORTED_ERRORS: Final = 5


class ErrorDetail(ResponseModel):
    """The ``error`` object of an OpenAI error response."""

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorResponse(ResponseModel):
    """Top-level OpenAI error response body."""

    error: ErrorDetail


def error_from_exception(error: ModelyardError) -> ErrorResponse:
    """Build an error body from a Modelyard exception."""
    return ErrorResponse(
        error=ErrorDetail(
            message=error.message, type=error.error_type, param=error.param, code=error.code
        )
    )


def format_location(location: Sequence[int | str]) -> str:
    """Render a validation error location like ``messages[0].content``."""
    rendered = ""
    for part in location:
        if isinstance(part, int):
            rendered += f"[{part}]"
        else:
            rendered += f".{part}" if rendered else part
    return rendered


def _describe(detail: Any) -> tuple[str, str]:
    location = format_location(
        [part for part in detail.get("loc", ()) if not str(part).startswith("function-")]
    )
    message = str(detail.get("msg", "invalid value")).removeprefix("Value error, ")
    if detail.get("type") == "extra_forbidden":
        message = "unrecognized parameter"
    return location, message


def error_from_validation(error: pydantic.ValidationError) -> ErrorResponse:
    """Build a 400 error body from a Pydantic validation error without echoing input values."""
    details = [_describe(item) for item in error.errors(include_input=False, include_url=False)]
    first_location = details[0][0] if details else None
    rendered = "; ".join(
        f"{location}: {message}" if location else message
        for location, message in details[:_MAX_REPORTED_ERRORS]
    )
    if len(details) > _MAX_REPORTED_ERRORS:
        rendered += f" (and {len(details) - _MAX_REPORTED_ERRORS} more)"
    return ErrorResponse(
        error=ErrorDetail(
            message=redact_text(f"Invalid request: {rendered}"),
            type="invalid_request_error",
            param=first_location or None,
            code="invalid_request",
        )
    )
