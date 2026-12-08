"""Server API keys: generation, salted-hash storage and constant-time verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from modelyard.exceptions import AuthenticationError, ValidationError
from modelyard.security.paths import open_private_file, secure_mkdir

__all__ = [
    "KEY_PREFIX",
    "ApiKeyRecord",
    "ApiKeyStore",
    "ApiKeyVerifier",
    "GeneratedKey",
    "SQLiteApiKeyStore",
    "hash_secret",
    "parse_key",
]

KEY_PREFIX: Final = "mdy"
_KEY_ID_BYTES: Final = 6
_SECRET_BYTES: Final = 32
_SALT_BYTES: Final = 16
_DIGEST_BYTES: Final = 32
_KEY_PATTERN: Final = re.compile(rf"^{KEY_PREFIX}_([0-9a-f]{{12}})_([A-Za-z0-9_\-]{{43}})$")
_NAME_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._\-]{0,63}$")
_SCRYPT_PARAMS: Final = {"n": 2**14, "r": 8, "p": 1}
_ARGON2_PARAMS: Final = {"t": 3, "m": 65536, "p": 4}

Algorithm = Literal["scrypt", "argon2id"]


class ApiKeyRecord(BaseModel):
    """Stored metadata and salted hash for one API key. Never contains the plaintext key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: str
    name: str
    algorithm: Algorithm
    params: dict[str, int]
    salt: bytes = Field(repr=False)
    digest: bytes = Field(repr=False)
    created_at: datetime
    revoked_at: datetime | None = None

    @property
    def active(self) -> bool:
        """Whether the key has not been revoked."""
        return self.revoked_at is None


@dataclass(frozen=True, slots=True)
class GeneratedKey:
    """A newly created key. ``plaintext`` is shown to the user once and never stored."""

    record: ApiKeyRecord
    plaintext: SecretStr


def _argon2_available() -> bool:
    try:
        import argon2.low_level  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _default_algorithm() -> Algorithm:
    return "argon2id" if _argon2_available() else "scrypt"


def hash_secret(secret: str, salt: bytes, algorithm: Algorithm, params: dict[str, int]) -> bytes:
    """Derive a fixed-length digest of ``secret`` with a memory-hard KDF."""
    if algorithm == "argon2id":
        from argon2.low_level import Type, hash_secret_raw  # noqa: PLC0415

        digest: bytes = hash_secret_raw(
            secret.encode(),
            salt,
            time_cost=params["t"],
            memory_cost=params["m"],
            parallelism=params["p"],
            hash_len=_DIGEST_BYTES,
            type=Type.ID,
        )
        return digest
    return hashlib.scrypt(
        secret.encode(),
        salt=salt,
        n=params["n"],
        r=params["r"],
        p=params["p"],
        maxmem=64 * 1024 * 1024,
        dklen=_DIGEST_BYTES,
    )


def parse_key(presented: str) -> tuple[str, str] | None:
    """Split a presented key into ``(key_id, secret)`` or return None if malformed."""
    match = _KEY_PATTERN.fullmatch(presented)
    return (match.group(1), match.group(2)) if match else None


def _new_record(name: str) -> tuple[ApiKeyRecord, SecretStr]:
    if not _NAME_PATTERN.fullmatch(name):
        raise ValidationError(
            "Key name must be 1-64 characters of letters, digits, space, '.', '_' or '-'."
        )
    key_id = secrets.token_hex(_KEY_ID_BYTES)
    secret = secrets.token_urlsafe(_SECRET_BYTES)
    algorithm = _default_algorithm()
    params = dict(_ARGON2_PARAMS if algorithm == "argon2id" else _SCRYPT_PARAMS)
    salt = secrets.token_bytes(_SALT_BYTES)
    record = ApiKeyRecord(
        key_id=key_id,
        name=name,
        algorithm=algorithm,
        params=params,
        salt=salt,
        digest=hash_secret(secret, salt, algorithm, params),
        created_at=datetime.now(UTC),
    )
    return record, SecretStr(f"{KEY_PREFIX}_{key_id}_{secret}")


class ApiKeyStore(ABC):
    """Persistence interface for API key records."""

    def create(self, name: str) -> GeneratedKey:
        """Generate, persist and return a new key; the plaintext is not stored."""
        record, plaintext = _new_record(name)
        self.save(record)
        return GeneratedKey(record=record, plaintext=plaintext)

    @abstractmethod
    def save(self, record: ApiKeyRecord) -> None:
        """Insert a new record."""

    @abstractmethod
    def get(self, key_id: str) -> ApiKeyRecord | None:
        """Return the record for ``key_id`` or None."""

    @abstractmethod
    def list_keys(self) -> list[ApiKeyRecord]:
        """Return all records, newest first."""

    @abstractmethod
    def revoke(self, key_id: str) -> bool:
        """Revoke a key. Returns False if it does not exist or was already revoked."""

    @abstractmethod
    def has_active_keys(self) -> bool:
        """Return True if at least one non-revoked key exists."""


_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    params TEXT NOT NULL,
    salt BLOB NOT NULL,
    digest BLOB NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
)
"""
_INSERT: Final = (
    "INSERT INTO api_keys (key_id, name, algorithm, params, salt, digest, created_at, revoked_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)
_SELECT_ONE: Final = (
    "SELECT key_id, name, algorithm, params, salt, digest, created_at, revoked_at "
    "FROM api_keys WHERE key_id = ?"
)
_SELECT_ALL: Final = (
    "SELECT key_id, name, algorithm, params, salt, digest, created_at, revoked_at "
    "FROM api_keys ORDER BY created_at DESC"
)


class SQLiteApiKeyStore(ApiKeyStore):
    """API key store in a SQLite file with owner-only permissions."""

    def __init__(self, path: Path):
        self._path = path
        secure_mkdir(path.parent)
        if not path.exists():
            os.close(open_private_file(path))
        with self._connect() as connection:
            connection.execute(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path, timeout=5.0)) as connection, connection:
            yield connection

    @staticmethod
    def _to_record(row: tuple[object, ...]) -> ApiKeyRecord:
        key_id, name, algorithm, params, salt, digest, created_at, revoked_at = row
        return ApiKeyRecord.model_validate(
            {
                "key_id": key_id,
                "name": name,
                "algorithm": algorithm,
                "params": json.loads(str(params)),
                "salt": salt,
                "digest": digest,
                "created_at": created_at,
                "revoked_at": revoked_at,
            }
        )

    def save(self, record: ApiKeyRecord) -> None:
        """Insert a new record."""
        with self._connect() as connection:
            connection.execute(
                _INSERT,
                (
                    record.key_id,
                    record.name,
                    record.algorithm,
                    json.dumps(record.params),
                    record.salt,
                    record.digest,
                    record.created_at.isoformat(),
                    record.revoked_at.isoformat() if record.revoked_at else None,
                ),
            )

    def get(self, key_id: str) -> ApiKeyRecord | None:
        """Return the record for ``key_id`` or None."""
        with self._connect() as connection:
            row = connection.execute(
                _SELECT_ONE,
                (key_id,),
            ).fetchone()
        return self._to_record(row) if row else None

    def list_keys(self) -> list[ApiKeyRecord]:
        """Return all records, newest first."""
        with self._connect() as connection:
            rows = connection.execute(_SELECT_ALL).fetchall()
        return [self._to_record(row) for row in rows]

    def revoke(self, key_id: str) -> bool:
        """Revoke a key. Returns False if it does not exist or was already revoked."""
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE key_id = ? AND revoked_at IS NULL",
                (datetime.now(UTC).isoformat(), key_id),
            )
        return cursor.rowcount == 1

    def has_active_keys(self) -> bool:
        """Return True if at least one non-revoked key exists."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM api_keys WHERE revoked_at IS NULL LIMIT 1"
            ).fetchone()
        return row is not None


class ApiKeyVerifier:
    """Verify presented keys in constant time with a short-lived, bounded positive cache.

    Cache entries are keyed by an HMAC of the presented key with a per-process pepper, so the
    plaintext key is never held in memory beyond the request.
    """

    def __init__(
        self,
        store: ApiKeyStore,
        *,
        cache_ttl: float = 30.0,
        cache_size: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._store = store
        self._cache_ttl = cache_ttl
        self._cache_size = cache_size
        self._clock = clock
        self._pepper = secrets.token_bytes(32)
        self._cache: OrderedDict[bytes, tuple[str, float]] = OrderedDict()
        self._lock = threading.Lock()
        self._dummy_salt = secrets.token_bytes(_SALT_BYTES)
        self._dummy_algorithm = _default_algorithm()

    def _fingerprint(self, presented: str) -> bytes:
        return hmac.new(self._pepper, presented.encode(), hashlib.sha256).digest()

    def _cached(self, fingerprint: bytes) -> str | None:
        with self._lock:
            entry = self._cache.get(fingerprint)
            if entry is None:
                return None
            key_id, expires_at = entry
            if expires_at <= self._clock():
                del self._cache[fingerprint]
                return None
            self._cache.move_to_end(fingerprint)
            return key_id

    def _remember(self, fingerprint: bytes, key_id: str) -> None:
        with self._lock:
            self._cache[fingerprint] = (key_id, self._clock() + self._cache_ttl)
            self._cache.move_to_end(fingerprint)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def invalidate(self) -> None:
        """Drop all cached verifications, e.g. after a revocation."""
        with self._lock:
            self._cache.clear()

    def _burn_time(self, secret: str) -> None:
        params = dict(_ARGON2_PARAMS if self._dummy_algorithm == "argon2id" else _SCRYPT_PARAMS)
        hash_secret(secret, self._dummy_salt, self._dummy_algorithm, params)

    def verify(self, presented: str) -> str:
        """Return the key id for a valid, active key.

        Raises:
            AuthenticationError: If the key is malformed, unknown, revoked or wrong.
        """
        parsed = parse_key(presented)
        if parsed is None:
            raise AuthenticationError("Invalid API key.")
        fingerprint = self._fingerprint(presented)
        cached = self._cached(fingerprint)
        if cached is not None:
            return cached
        key_id, secret = parsed
        record = self._store.get(key_id)
        if record is None:
            self._burn_time(secret)
            raise AuthenticationError("Invalid API key.")
        digest = hash_secret(secret, record.salt, record.algorithm, record.params)
        if not hmac.compare_digest(digest, record.digest) or not record.active:
            raise AuthenticationError("Invalid API key.")
        self._remember(fingerprint, key_id)
        return key_id
