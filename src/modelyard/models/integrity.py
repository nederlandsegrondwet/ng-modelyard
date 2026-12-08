from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path
from typing import TYPE_CHECKING, Final

from modelyard.exceptions import IntegrityError

if TYPE_CHECKING:
    from hashlib import _Hash

__all__ = ["CHUNK_SIZE", "hash_file", "is_sha256", "verify_digest", "verify_file"]

CHUNK_SIZE: Final = 1024 * 1024
_SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")


def is_sha256(value: str) -> bool:
    return _SHA256_PATTERN.fullmatch(value) is not None


def hash_file(path: Path, digest: _Hash | None = None) -> _Hash:
    hasher = digest if digest is not None else hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            hasher.update(chunk)
    return hasher


def verify_digest(actual: str, expected: str, *, name: str) -> None:
    if not hmac.compare_digest(actual.lower(), expected.lower()):
        raise IntegrityError(
            f"Checksum mismatch for '{name}': expected {expected[:16]}..., got {actual[:16]}... "
            "The file was discarded."
        )


def verify_file(path: Path, expected_sha256: str, expected_size: int | None = None) -> None:
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise IntegrityError(
            f"Size mismatch for '{path.name}': expected {expected_size} bytes, got {size}."
        )
    verify_digest(hash_file(path).hexdigest(), expected_sha256, name=path.name)
