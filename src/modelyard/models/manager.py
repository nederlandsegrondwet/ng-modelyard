from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from modelyard.config import LocalSettings
from modelyard.core.engine import EngineSpec
from modelyard.exceptions import ModelNotFoundError
from modelyard.models.downloader import Downloader, ProgressCallback, RemoteModel
from modelyard.models.gguf import ModelMetadata, read_gguf_metadata
from modelyard.models.hardware import (
    HardwareInfo,
    LoadPlan,
    choose_quantization,
    detect_hardware,
    plan_load,
)
from modelyard.models.registry import (
    BITS_PER_WEIGHT,
    ModelReference,
    ModelRegistry,
    ModelSpec,
    parse_reference,
)
from modelyard.security.paths import safe_join, secure_mkdir, validate_gguf_file

__all__ = ["LocalModel", "ModelManager"]

_PREFERRED_QUANT: Final = "Q4_K_M"
_SPLIT_MARKER: Final = "-of-"
_EMBEDDING_CONTEXT: Final = 8192


@dataclass(frozen=True, slots=True)
class LocalModel:
    name: str
    path: Path
    size: int
    repo_id: str
    filename: str
    alias: str | None


def _repo_dir(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def _quant_of(filename: str) -> str | None:
    upper = filename.upper()
    return next((quant for quant in BITS_PER_WEIGHT if quant in upper), None)


def _matches_quant(filename: str, quant: str | None) -> bool:
    return quant is None or quant.upper() in filename.upper()


class ModelManager:
    def __init__(
        self,
        models_dir: Path,
        registry: ModelRegistry,
        downloader: Downloader,
        settings: LocalSettings,
        *,
        hardware: Callable[[], HardwareInfo] = detect_hardware,
    ):
        self._root = secure_mkdir(models_dir)
        self._registry = registry
        self._downloader = downloader
        self._settings = settings
        self._detect = hardware
        self._hardware: HardwareInfo | None = None
        self._lock = threading.Lock()

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def models_dir(self) -> Path:
        return self._root

    def hardware(self) -> HardwareInfo:
        with self._lock:
            if self._hardware is None:
                self._hardware = self._detect()
            return self._hardware

    def spec_for(self, model_id: str) -> ModelSpec | None:
        reference = parse_reference(model_id, self._registry)
        return self._registry.get(reference.name) if reference.kind == "alias" else None

    def list_local(self) -> list[LocalModel]:
        models: list[LocalModel] = []
        for path in sorted(self._root.glob("*/*.gguf")):
            if not path.is_file() or path.is_symlink():
                continue
            repo_id = path.parent.name.replace("--", "/", 1)
            spec = self._registry.find_by_file(repo_id, path.name)
            quant = _quant_of(path.name)
            name = f"{spec.alias}:{quant}" if spec and quant else path.stem
            models.append(
                LocalModel(
                    name,
                    path,
                    path.stat().st_size,
                    repo_id,
                    path.name,
                    spec.alias if spec else None,
                )
            )
        return models

    def search(self, query: str, limit: int = 20) -> list[RemoteModel]:
        return self._downloader.search(query, limit)

    def _candidates(self, reference: ModelReference) -> list[Path]:
        if reference.kind == "alias":
            spec = self._registry.get(reference.name)
            if spec is None:
                return []
            directory = safe_join(self._root, _repo_dir(spec.repo_id))
            names = (
                [spec.filename(reference.quantization)]
                if reference.quantization
                else sorted(spec.files.values(), key=lambda name: name != spec.filename(None))
            )
            return [directory / name for name in names]
        if reference.kind == "repo_file" and reference.filename is not None:
            return [safe_join(self._root, _repo_dir(reference.name), reference.filename)]
        if reference.kind == "repo":
            directory = safe_join(self._root, _repo_dir(reference.name))
            files = sorted(directory.glob("*.gguf")) if directory.is_dir() else []
            return [path for path in files if _matches_quant(path.name, reference.quantization)]
        stem = reference.name.removesuffix(".gguf").lower()
        return [model.path for model in self.list_local() if model.path.stem.lower() == stem]

    def find_local(self, model_id: str) -> Path | None:
        reference = parse_reference(model_id, self._registry)
        for candidate in self._candidates(reference):
            if candidate.is_file():
                return validate_gguf_file(self._root, candidate)
        return None

    def _remote_target(self, reference: ModelReference) -> tuple[str, str]:
        if reference.kind == "alias":
            spec = self._registry.get(reference.name)
            if spec is None:
                raise ModelNotFoundError(reference.name)
            quant = reference.quantization or choose_quantization(self.hardware(), spec)
            return spec.repo_id, spec.filename(quant)
        if reference.kind == "repo_file" and reference.filename is not None:
            return reference.name, reference.filename
        if reference.kind == "repo":
            return reference.name, self._pick_repo_file(reference)
        raise ModelNotFoundError(reference.name)

    def _pick_repo_file(self, reference: ModelReference) -> str:
        files = [
            name
            for name in self._downloader.list_gguf_files(reference.name)
            if _SPLIT_MARKER not in name and _matches_quant(name, reference.quantization)
        ]
        if not files:
            raise ModelNotFoundError(f"{reference.name}:{reference.quantization or 'gguf'}")
        preferred = [name for name in files if _PREFERRED_QUANT in name.upper()]
        return (preferred or files)[0]

    def pull(self, model_id: str, progress: ProgressCallback | None = None) -> Path:
        reference = parse_reference(model_id, self._registry)
        repo_id, filename = self._remote_target(reference)
        destination = safe_join(self._root, _repo_dir(repo_id), filename)
        if destination.is_file():
            return validate_gguf_file(self._root, destination)
        remote = self._downloader.resolve(repo_id, filename)
        self._downloader.download(remote, destination, progress)
        return validate_gguf_file(self._root, destination)

    def delete(self, model_id: str) -> list[Path]:
        reference = parse_reference(model_id, self._registry)
        removed: list[Path] = []
        for candidate in self._candidates(reference):
            for path in (candidate, candidate.with_name(candidate.name + ".part")):
                if path.is_file() and not path.is_symlink():
                    path.unlink()
                    removed.append(path)
        if not removed:
            raise ModelNotFoundError(model_id)
        for directory in {path.parent for path in removed}:
            if directory != self._root and not any(directory.iterdir()):
                directory.rmdir()
        return removed

    def resolve_path(self, model_id: str, *, allow_pull: bool) -> Path:
        path = self.find_local(model_id)
        if path is not None:
            return path
        if not allow_pull:
            raise ModelNotFoundError(model_id)
        return self.pull(model_id)

    def metadata(self, model_id: str) -> ModelMetadata:
        return read_gguf_metadata(self.resolve_path(model_id, allow_pull=False))

    def plan(self, path: Path, metadata: ModelMetadata) -> LoadPlan:
        settings = self._settings
        return plan_load(
            self.hardware(),
            model_bytes=path.stat().st_size,
            trained_context=metadata.context_length,
            block_count=metadata.block_count,
            context_size=settings.context_size,
            n_gpu_layers=settings.n_gpu_layers,
            threads=settings.threads,
        )

    def engine_spec(self, model_id: str, *, embedding: bool, allow_pull: bool) -> EngineSpec:
        path = self.resolve_path(model_id, allow_pull=allow_pull)
        metadata = read_gguf_metadata(path)
        plan = self.plan(path, metadata)
        context = plan.context_size
        batch = self._settings.batch_size
        if embedding:
            context = min(metadata.context_length or context, _EMBEDDING_CONTEXT)
            batch = context
        return EngineSpec(
            model_id=model_id,
            path=path,
            context_size=context,
            n_gpu_layers=plan.n_gpu_layers,
            threads=plan.threads,
            batch_size=batch,
            embedding=embedding,
            extra={"n_ubatch": batch} if embedding else {},
        )
