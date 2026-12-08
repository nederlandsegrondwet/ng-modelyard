from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Final

from modelyard.exceptions import OptionalDependencyError
from modelyard.security.paths import is_within

__all__ = ["DEFAULT_EXCLUDED_DIRECTORIES", "DEFAULT_SECRET_PATTERNS", "IGNORE_FILES", "FileWalker"]

IGNORE_FILES: Final = (".gitignore", ".modelyardignore")
MAX_IGNORE_FILE_BYTES: Final = 256 * 1024

DEFAULT_SECRET_PATTERNS: Final = (
    ".env",
    ".env.*",
    "*.env",
    ".envrc",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    "*.gpg",
    "*.asc",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*.ppk",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".git-credentials",
    "credentials",
    "credentials.*",
    "secrets.*",
    "*secret*.json",
    "*secret*.yaml",
    "*secret*.yml",
    "*.tfstate",
    "*.tfvars",
    "service-account*.json",
)
DEFAULT_EXCLUDED_DIRECTORIES: Final = (
    ".git/",
    ".hg/",
    ".svn/",
    ".ssh/",
    ".aws/",
    ".gnupg/",
    ".kube/",
    ".docker/",
    "node_modules/",
    "__pycache__/",
    ".venv/",
    "venv/",
    ".tox/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
)


def _compile(lines: list[str]) -> Any:
    try:
        from pathspec import GitIgnoreSpec  # noqa: PLC0415
    except ImportError as error:
        raise OptionalDependencyError("pathspec", "rag") from error
    return GitIgnoreSpec.from_lines(lines)


class _Spec:
    def __init__(self, base: Path, lines: Iterable[str]):
        self.base = base
        self.spec = _compile(list(lines))

    def matches(self, path: Path, is_dir: bool) -> bool:
        relative = path.relative_to(self.base).as_posix()
        return bool(self.spec.match_file(f"{relative}/" if is_dir else relative))


def _read_ignore(path: Path) -> list[str]:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_IGNORE_FILE_BYTES:
            return []
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


class FileWalker:
    def __init__(
        self,
        root: Path,
        *,
        include_hidden: bool = False,
        respect_gitignore: bool = True,
        extra_patterns: Iterable[str] = (),
    ):
        self._root = root.resolve()
        self._include_hidden = include_hidden
        self._ignore_files = IGNORE_FILES if respect_gitignore else IGNORE_FILES[1:]
        self._builtin = _Spec(
            self._root, [*DEFAULT_SECRET_PATTERNS, *DEFAULT_EXCLUDED_DIRECTORIES, *extra_patterns]
        )
        self.truncated = False

    @property
    def root(self) -> Path:
        return self._root

    def _specs_for(self, directory: Path, inherited: list[_Spec]) -> list[_Spec]:
        lines = [line for name in self._ignore_files for line in _read_ignore(directory / name)]
        return [*inherited, _Spec(directory, lines)] if lines else inherited

    def _skipped(self, path: Path, is_dir: bool, specs: list[_Spec]) -> bool:
        if path.is_symlink() or not is_within(self._root, path):
            return True
        if self._builtin.matches(path, is_dir):
            return True
        if path.name.startswith(".") and not self._include_hidden:
            return True
        return any(spec.matches(path, is_dir) for spec in specs)

    def walk(self, max_files: int) -> Iterator[Path]:
        self.truncated = False
        inherited: dict[Path, list[_Spec]] = {self._root: []}
        produced = 0
        for current, directories, files in os.walk(self._root, followlinks=False):
            directory = Path(current)
            specs = self._specs_for(directory, inherited.pop(directory, []))
            directories[:] = sorted(
                name for name in directories if not self._skipped(directory / name, True, specs)
            )
            for name in directories:
                inherited[directory / name] = specs
            for name in sorted(files):
                path = directory / name
                if self._skipped(path, False, specs) or not path.is_file():
                    continue
                if produced >= max_files:
                    self.truncated = True
                    return
                produced += 1
                yield path
