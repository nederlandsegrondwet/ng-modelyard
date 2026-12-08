"""Bounded reader for GGUF file metadata (header key/value pairs only, never tensor data)."""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Final

from modelyard.exceptions import PathSecurityError
from modelyard.security.paths import GGUF_MAGIC

__all__ = ["ModelMetadata", "metadata_from_mapping", "read_gguf_metadata"]

_MAX_KV_COUNT: Final = 65_536
_MAX_STRING_BYTES: Final = 4 * 1024 * 1024
_MAX_ARRAY_LENGTH: Final = 16_000_000
_SUPPORTED_VERSIONS: Final = frozenset({2, 3})
_STRING_TYPE: Final = 8
_ARRAY_TYPE: Final = 9
_SCALARS: Final[Mapping[int, str]] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
    12: "<d",
}

Scalar = int | float | bool | str


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Model facts read from GGUF metadata."""

    architecture: str | None = None
    name: str | None = None
    context_length: int | None = None
    block_count: int | None = None
    chat_template: str | None = None
    raw: Mapping[str, str] = field(default_factory=dict)


def metadata_from_mapping(values: Mapping[str, str]) -> ModelMetadata:
    """Build :class:`ModelMetadata` from a flat string mapping (e.g. llama.cpp's ``metadata``)."""
    architecture = values.get("general.architecture")

    def integer(key: str) -> int | None:
        raw = values.get(f"{architecture}.{key}") if architecture else None
        try:
            return int(raw) if raw is not None else None
        except ValueError:
            return None

    return ModelMetadata(
        architecture=architecture,
        name=values.get("general.name"),
        context_length=integer("context_length"),
        block_count=integer("block_count"),
        chat_template=values.get("tokenizer.chat_template"),
        raw=dict(values),
    )


class _Reader:
    def __init__(self, handle: BinaryIO):
        self._handle = handle

    def exact(self, size: int) -> bytes:
        data = self._handle.read(size)
        if len(data) != size:
            raise PathSecurityError("GGUF header is truncated.")
        return data

    def unpack(self, fmt: str) -> Scalar:
        value: Scalar = struct.unpack(fmt, self.exact(struct.calcsize(fmt)))[0]
        return value

    def count(self, limit: int) -> int:
        value = int(self.unpack("<Q"))
        if value > limit:
            raise PathSecurityError("GGUF header declares an implausible size.")
        return value

    def string(self) -> str:
        return self.exact(self.count(_MAX_STRING_BYTES)).decode("utf-8", errors="replace")

    def value(self, value_type: int) -> Scalar | None:
        if value_type == _STRING_TYPE:
            return self.string()
        if value_type == _ARRAY_TYPE:
            self.skip_array()
            return None
        fmt = _SCALARS.get(value_type)
        if fmt is None:
            raise PathSecurityError(f"GGUF header has unknown value type {value_type}.")
        return self.unpack(fmt)

    def skip_array(self) -> None:
        item_type = int(self.unpack("<I"))
        length = self.count(_MAX_ARRAY_LENGTH)
        if item_type == _STRING_TYPE:
            for _ in range(length):
                self._handle.seek(self.count(_MAX_STRING_BYTES), 1)
            return
        fmt = _SCALARS.get(item_type)
        if fmt is None:
            raise PathSecurityError("GGUF header has an unsupported nested array.")
        self._handle.seek(struct.calcsize(fmt) * length, 1)


def _read_pairs(reader: _Reader, keep: Callable[[str], bool]) -> dict[str, str]:
    values: dict[str, str] = {}
    for _ in range(reader.count(_MAX_KV_COUNT)):
        key = reader.string()
        value = reader.value(int(reader.unpack("<I")))
        if value is not None and keep(key):
            values[key] = str(value).lower() if isinstance(value, bool) else str(value)
    return values


def read_gguf_metadata(path: Path) -> ModelMetadata:
    """Read and validate the GGUF header of ``path``.

    Raises:
        PathSecurityError: If the file is not a well-formed GGUF file.
    """
    with path.open("rb") as handle:
        reader = _Reader(handle)
        if reader.exact(len(GGUF_MAGIC)) != GGUF_MAGIC:
            raise PathSecurityError(f"'{path.name}' is not a GGUF file.")
        if int(reader.unpack("<I")) not in _SUPPORTED_VERSIONS:
            raise PathSecurityError(f"'{path.name}' uses an unsupported GGUF version.")
        reader.count(2**40)
        values = _read_pairs(reader, lambda key: not key.startswith("tokenizer.ggml."))
    return metadata_from_mapping(values)
