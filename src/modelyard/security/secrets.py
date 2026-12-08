"""Secret sources: ``${VAR}`` references resolved from the environment or a 0600 secrets file."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from pydantic import SecretStr

from modelyard.exceptions import ConfigError, PathSecurityError
from modelyard.security.paths import check_private_file

__all__ = [
    "MAX_SECRETS_FILE_BYTES",
    "SecretResolver",
    "is_secret_reference",
    "load_secrets_file",
]

MAX_SECRETS_FILE_BYTES: Final = 64 * 1024
_REFERENCE_PATTERN: Final = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]{0,127})\}$")
_NAME_PATTERN: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")


def is_secret_reference(value: str) -> bool:
    """Return True when ``value`` is exactly a ``${NAME}`` reference."""
    return _REFERENCE_PATTERN.fullmatch(value) is not None


def _parse_line(line: str, number: int) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    name, separator, value = stripped.removeprefix("export ").partition("=")
    name = name.strip()
    if not separator or not _NAME_PATTERN.fullmatch(name):
        raise ConfigError(f"Secrets file line {number} must look like NAME=value.")
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return name, value


def load_secrets_file(path: Path) -> dict[str, SecretStr]:
    """Load ``NAME=value`` pairs from a private secrets file.

    Raises:
        ConfigError: If the file is missing, too large, too permissive or malformed.
    """
    try:
        check_private_file(path)
        if path.stat().st_size > MAX_SECRETS_FILE_BYTES:
            raise ConfigError(f"Secrets file exceeds {MAX_SECRETS_FILE_BYTES} bytes.")
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigError(f"Secrets file '{path}' does not exist.") from error
    except PathSecurityError as error:
        raise ConfigError(error.message) from error
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"Secrets file '{path}' could not be read.") from error
    secrets: dict[str, SecretStr] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        parsed = _parse_line(line, number)
        if parsed is not None:
            secrets[parsed[0]] = SecretStr(parsed[1])
    return secrets


class SecretResolver:
    """Resolve secret names from the environment first, then from the secrets file."""

    def __init__(self, environ: Mapping[str, str], file_secrets: Mapping[str, SecretStr]):
        self._environ = environ
        self._file_secrets = file_secrets

    def lookup(self, name: str) -> SecretStr | None:
        """Return the secret called ``name`` or None if it is not defined anywhere."""
        value = self._environ.get(name)
        if value:
            return SecretStr(value)
        return self._file_secrets.get(name)
