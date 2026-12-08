from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final

import httpx
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_api import RepoFile
from pydantic import SecretStr

from modelyard.exceptions import (
    DownloadError,
    InsufficientDiskSpaceError,
    IntegrityError,
    ModelNotFoundError,
)
from modelyard.models.integrity import CHUNK_SIZE, hash_file, is_sha256, verify_digest
from modelyard.security.paths import open_private_file, secure_mkdir
from modelyard.version import __version__

if TYPE_CHECKING:
    from hashlib import _Hash

__all__ = ["Downloader", "ProgressCallback", "RemoteFile", "RemoteModel"]

ProgressCallback = Callable[[int, int], None]

_MAX_REDIRECTS: Final = 5
_TRUSTED_SUFFIXES: Final = ("huggingface.co", "hf.co")
_REDIRECT_CODES: Final = frozenset({301, 302, 303, 307, 308})
_REPO_PATTERN: Final = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,95}/[A-Za-z0-9][A-Za-z0-9._\-]{0,95}$"
)
_FILE_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,199}\.gguf$")


@dataclass(frozen=True, slots=True)
class RemoteFile:
    repo_id: str
    filename: str
    revision: str
    size: int
    sha256: str
    url: str


@dataclass(slots=True)
class _Transfer:
    remote: RemoteFile
    partial: Path
    offset: int
    hasher: _Hash
    progress: ProgressCallback | None


@dataclass(frozen=True, slots=True)
class RemoteModel:
    repo_id: str
    downloads: int
    likes: int


def _check_names(repo_id: str, filename: str | None = None) -> None:
    if not _REPO_PATTERN.fullmatch(repo_id):
        raise ModelNotFoundError(repo_id)
    if filename is not None and not _FILE_PATTERN.fullmatch(filename):
        raise ModelNotFoundError(f"{repo_id}/{filename}")


class Downloader:
    def __init__(
        self,
        *,
        endpoint: str = "https://huggingface.co",
        token: SecretStr | None = None,
        read_timeout: float = 60.0,
        headroom_bytes: int = 1024**3,
        transport: httpx.BaseTransport | None = None,
        api: HfApi | None = None,
    ):
        self._endpoint = endpoint.rstrip("/")
        self._endpoint_host = httpx.URL(self._endpoint).host
        self._token = token
        self._timeout = httpx.Timeout(read_timeout, connect=15.0)
        self._headroom = headroom_bytes
        self._transport = transport
        secret = token.get_secret_value() if token else None
        self._api = api or HfApi(endpoint=self._endpoint, token=secret or False)

    def _hub_call(self, label: str, call: Callable[[], Any]) -> Any:
        try:
            return call()
        except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
            raise ModelNotFoundError(label) from error
        except (HfHubHTTPError, httpx.HTTPError, OSError) as error:
            raise DownloadError(f"Hugging Face request for '{label}' failed: {error}") from error

    def search(self, query: str, limit: int = 20) -> list[RemoteModel]:
        models = self._hub_call(
            query,
            lambda: list(
                self._api.list_models(
                    search=query[:100],
                    filter="gguf",
                    sort="downloads",
                    limit=max(1, min(limit, 50)),
                )
            ),
        )
        return [
            RemoteModel(model.id, int(model.downloads or 0), int(model.likes or 0))
            for model in models
        ]

    def list_gguf_files(self, repo_id: str, revision: str = "main") -> list[str]:
        _check_names(repo_id)
        files = self._hub_call(
            repo_id, lambda: self._api.list_repo_files(repo_id, revision=revision)
        )
        return sorted(name for name in files if _FILE_PATTERN.fullmatch(name))

    def resolve(self, repo_id: str, filename: str, revision: str = "main") -> RemoteFile:
        _check_names(repo_id, filename)
        label = f"{repo_id}/{filename}"
        commit = self._hub_call(label, lambda: self._api.model_info(repo_id, revision=revision)).sha
        infos = self._hub_call(
            label, lambda: self._api.get_paths_info(repo_id, [filename], revision=commit)
        )
        info = next((item for item in infos if isinstance(item, RepoFile)), None)
        if info is None:
            raise ModelNotFoundError(label)
        sha256 = info.lfs.sha256 if info.lfs is not None else ""
        if not is_sha256(sha256 or ""):
            raise DownloadError(
                f"'{label}' has no published SHA-256 checksum; refusing to download."
            )
        url = hf_hub_url(repo_id, filename, revision=commit, endpoint=self._endpoint)
        return RemoteFile(repo_id, filename, commit, int(info.size), sha256, url)

    def download(
        self, remote: RemoteFile, destination: Path, progress: ProgressCallback | None = None
    ) -> Path:
        secure_mkdir(destination.parent)
        partial = destination.with_name(destination.name + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > remote.size:
            partial.unlink()
            offset = 0
        self._check_disk(destination.parent, remote.size - offset)
        hasher = hash_file(partial) if offset else hashlib.sha256()
        try:
            if offset < remote.size:
                hasher = self._fetch(_Transfer(remote, partial, offset, hasher, progress))
            if partial.stat().st_size != remote.size:
                raise DownloadError(
                    f"Download of '{remote.filename}' is incomplete; retry to resume."
                )
            verify_digest(hasher.hexdigest(), remote.sha256, name=remote.filename)
        except IntegrityError:
            partial.unlink(missing_ok=True)
            raise
        except httpx.HTTPError as error:
            raise DownloadError(
                f"Download of '{remote.filename}' was interrupted ({type(error).__name__}); "
                "run the same command again to resume."
            ) from error
        partial.replace(destination)
        destination.chmod(0o600)
        return destination

    def _check_disk(self, directory: Path, remaining: int) -> None:
        free = shutil.disk_usage(directory).free
        if free < remaining + self._headroom:
            raise InsufficientDiskSpaceError(
                f"Not enough disk space: need {(remaining + self._headroom) / 1e9:.1f} GB "
                f"(including headroom), have {free / 1e9:.1f} GB free."
            )

    def _trusted(self, url: httpx.URL) -> bool:
        host = url.host.lower()
        return url.scheme == "https" and (
            host == self._endpoint_host
            or any(host == suffix or host.endswith(f".{suffix}") for suffix in _TRUSTED_SUFFIXES)
        )

    def _headers(self, url: httpx.URL, offset: int) -> dict[str, str]:
        headers = {"User-Agent": f"modelyard/{__version__}"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        if self._token is not None and url.host == self._endpoint_host:
            headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        return headers

    def _fetch(self, transfer: _Transfer) -> _Hash:
        url = httpx.URL(transfer.remote.url)
        with httpx.Client(
            follow_redirects=False,
            timeout=self._timeout,
            trust_env=False,
            transport=self._transport,
        ) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                if not self._trusted(url):
                    raise DownloadError(f"Refusing to download from untrusted host '{url.host}'.")
                headers = self._headers(url, transfer.offset)
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in _REDIRECT_CODES:
                        url = url.join(response.headers.get("location", ""))
                        continue
                    return self._receive(response, transfer)
        raise DownloadError(f"Too many redirects while downloading '{transfer.remote.filename}'.")

    @staticmethod
    def _receive(response: httpx.Response, transfer: _Transfer) -> _Hash:
        if transfer.offset and response.status_code == 200:
            transfer.offset, transfer.hasher = 0, hashlib.sha256()
        elif response.status_code not in (200, 206):
            raise DownloadError(
                f"Download of '{transfer.remote.filename}' failed with HTTP {response.status_code}."
            )
        descriptor = open_private_file(transfer.partial, append=transfer.offset > 0)
        with os.fdopen(descriptor, "ab" if transfer.offset else "wb") as handle:
            Downloader._stream_to(response, handle, transfer)
        return transfer.hasher

    @staticmethod
    def _stream_to(response: httpx.Response, handle: BinaryIO, transfer: _Transfer) -> None:
        written = transfer.offset
        size = transfer.remote.size
        for chunk in response.iter_bytes(CHUNK_SIZE):
            written += len(chunk)
            if written > size:
                raise IntegrityError(
                    f"Server sent more data than expected for '{transfer.remote.filename}'."
                )
            handle.write(chunk)
            transfer.hasher.update(chunk)
            if transfer.progress is not None:
                transfer.progress(written, size)
