from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final

from pydantic import BaseModel

__all__ = ["CACHE_KEY_VERSION", "cache_key", "canonicalize", "is_cacheable"]

CACHE_KEY_VERSION: Final = 1
_VOLATILE_FIELDS: Final = frozenset({"stream", "stream_options", "user"})


def canonicalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return canonicalize(value.model_dump(mode="json", by_alias=True, exclude_none=True))
    if isinstance(value, Mapping):
        return {
            str(key): canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if item is not None
        }
    if isinstance(value, list | tuple):
        return [canonicalize(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def cache_key(endpoint: str, scope: str | None, request: BaseModel | Mapping[str, Any]) -> str:
    body = canonicalize(request)
    if isinstance(body, dict):
        body = {key: item for key, item in body.items() if key not in _VOLATILE_FIELDS}
    document = {"v": CACHE_KEY_VERSION, "endpoint": endpoint, "scope": scope, "body": body}
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def is_cacheable(request: BaseModel, *, allow_nonzero_temperature: bool) -> bool:
    if getattr(request, "stream", False):
        return False
    if allow_nonzero_temperature:
        return True
    temperature = getattr(request, "temperature", None)
    return temperature is not None and temperature == 0
