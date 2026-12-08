from __future__ import annotations

import os
import re
import stat
import sys
from pathlib import Path
from typing import Final

from modelyard.exceptions import PathSecurityError

__all__ = [
    "GGUF_MAGIC",
    "MAX_MODEL_ID_LENGTH",
    "check_private_file",
    "ensure_within",
    "is_within",
    "open_private_file",
    "safe_join",
    "secure_mkdir",
    "validate_gguf_file",
    "validate_model_id",
]

MAX_MODEL_ID_LENGTH: Final = 256
GGUF_MAGIC: Final = b"GGUF"
_MODEL_ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+\-]*(/[A-Za-z0-9._:@+\-]+)*$")
_FORBIDDEN_COMPONENTS: Final = frozenset({".", ".."})
_IS_POSIX: Final = sys.platform != "win32"


def validate_model_id(model_id: str) -> str:
    if not model_id or len(model_id) > MAX_MODEL_ID_LENGTH:
        raise PathSecurityError(
            f"Model id must be 1-{MAX_MODEL_ID_LENGTH} characters.", param="model"
        )
    if not _MODEL_ID_PATTERN.fullmatch(model_id):
        raise PathSecurityError(
            "Model id may only contain letters, digits and . _ - : @ + / "
            "and must not start with a separator.",
            param="model",
        )
    if any(part in _FORBIDDEN_COMPONENTS for part in model_id.split("/")):
        raise PathSecurityError("Model id must not contain '.' or '..' segments.", param="model")
    return model_id


def _validate_relative_part(part: str) -> None:
    if not part or "\x00" in part or "\\" in part:
        raise PathSecurityError("Path segment is empty or contains forbidden characters.")
    candidate = Path(part)
    if candidate.is_absolute() or candidate.drive or part.startswith("/"):
        raise PathSecurityError("Absolute paths are not allowed.")
    if any(segment == ".." for segment in candidate.parts):
        raise PathSecurityError("Path traversal ('..') is not allowed.")


def is_within(base: Path, candidate: Path) -> bool:
    resolved_base = base.resolve()
    resolved = candidate.resolve()
    return resolved == resolved_base or resolved.is_relative_to(resolved_base)


def ensure_within(base: Path, candidate: Path) -> Path:
    if not is_within(base, candidate):
        raise PathSecurityError("Path resolves outside of its allowed directory.")
    return candidate.resolve()


def safe_join(base: Path, *parts: str) -> Path:
    for part in parts:
        _validate_relative_part(part)
    return ensure_within(base, base.joinpath(*parts))


def secure_mkdir(path: Path, mode: int = 0o700) -> Path:
    path.mkdir(mode=mode, parents=True, exist_ok=True)
    if _IS_POSIX:
        path.chmod(mode)
    return path


def open_private_file(path: Path, *, append: bool = False) -> int:
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags, 0o600)
    if _IS_POSIX:
        os.fchmod(descriptor, 0o600)
    return descriptor


def check_private_file(path: Path) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise PathSecurityError(f"{path.name} must be a regular file, not a link.")
    if not _IS_POSIX:
        return
    if info.st_uid != os.getuid():
        raise PathSecurityError(f"{path.name} must be owned by the current user.")
    if info.st_mode & 0o077:
        raise PathSecurityError(
            f"{path.name} has permissions {oct(info.st_mode & 0o777)}; "
            f"run 'chmod 600 {path}' so only you can read it."
        )


def validate_gguf_file(base: Path, candidate: Path) -> Path:
    resolved = ensure_within(base, candidate)
    if resolved.suffix.lower() != ".gguf":
        raise PathSecurityError("Only .gguf model files can be loaded.")
    if not resolved.is_file():
        raise PathSecurityError(f"Model file '{resolved.name}' does not exist.")
    with resolved.open("rb") as handle:
        if handle.read(len(GGUF_MAGIC)) != GGUF_MAGIC:
            raise PathSecurityError(f"'{resolved.name}' is not a valid GGUF file.")
    return resolved
