from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Annotated, Any, Final

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo

from modelyard.security.paths import MAX_MODEL_ID_LENGTH, validate_model_id

__all__ = [
    "DEFAULT_LIMITS",
    "MAX_JSON_DEPTH",
    "ModelId",
    "RequestLimits",
    "ResponseModel",
    "StopSequences",
    "StreamOptions",
    "StrictModel",
    "Usage",
    "check_json_depth",
    "limits_from",
    "new_id",
    "unix_time",
    "validate_logit_bias",
    "validate_stop",
]

MAX_JSON_DEPTH: Final = 32


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_max_length=2_000_000, populate_by_name=True)


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


@dataclass(frozen=True, slots=True)
class RequestLimits:
    max_messages: int = 256
    max_message_chars: int = 200_000
    max_tokens: int = 8192
    max_tools: int = 64
    max_tool_schema_chars: int = 65_536
    max_stop_sequences: int = 4
    max_stop_chars: int = 256
    max_n: int = 4
    max_embedding_inputs: int = 256
    max_embedding_input_chars: int = 32_000
    max_prompts: int = 16
    max_prompt_chars: int = 200_000
    max_logit_bias_entries: int = 300


DEFAULT_LIMITS: Final = RequestLimits()


def limits_from(info: ValidationInfo) -> RequestLimits:
    context = info.context
    if isinstance(context, dict):
        limits = context.get("limits")
        if isinstance(limits, RequestLimits):
            return limits
    return DEFAULT_LIMITS


def _depth(value: Any, depth: int) -> int:
    if depth > MAX_JSON_DEPTH:
        return depth
    if isinstance(value, dict):
        return max((_depth(item, depth + 1) for item in value.values()), default=depth)
    if isinstance(value, list):
        return max((_depth(item, depth + 1) for item in value), default=depth)
    return depth


def check_json_depth(value: dict[str, Any]) -> dict[str, Any]:
    if _depth(value, 0) > MAX_JSON_DEPTH:
        raise ValueError(f"JSON nesting must not exceed {MAX_JSON_DEPTH} levels")
    return value


ModelId = Annotated[
    str, Field(min_length=1, max_length=MAX_MODEL_ID_LENGTH), AfterValidator(validate_model_id)
]
StopSequences = str | list[Annotated[str, Field(min_length=1)]] | None


class StreamOptions(StrictModel):
    include_usage: bool = False


class Usage(ResponseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def new_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_urlsafe(18)}"


def unix_time() -> int:
    return int(time.time())


def validate_stop(stop: StopSequences, limits: RequestLimits) -> StopSequences:
    sequences = [stop] if isinstance(stop, str) else (stop or [])
    if len(sequences) > limits.max_stop_sequences:
        raise ValueError(f"at most {limits.max_stop_sequences} stop sequences are allowed")
    if any(len(sequence) > limits.max_stop_chars for sequence in sequences):
        raise ValueError(f"stop sequences must be at most {limits.max_stop_chars} characters")
    return stop


def validate_logit_bias(
    bias: dict[str, int] | None, limits: RequestLimits
) -> dict[str, int] | None:
    if bias is None:
        return None
    if len(bias) > limits.max_logit_bias_entries:
        raise ValueError(f"logit_bias may contain at most {limits.max_logit_bias_entries} entries")
    for token, value in bias.items():
        if not token.isdigit() or not -100 <= value <= 100:
            raise ValueError("logit_bias keys must be token ids and values between -100 and 100")
    return bias
