from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from modelyard.config import RagSettings
from modelyard.models.integrity import hash_file
from modelyard.rag.chunker import Chunker
from modelyard.rag.embedder import Embedder
from modelyard.rag.ignore import FileWalker
from modelyard.rag.loaders import LoadedDocument, LoaderRegistry, UnsupportedDocumentError
from modelyard.rag.store import SourceState, StoredChunk, VectorStore
from modelyard.utils.asyncio import run_blocking

__all__ = ["IndexReport", "Indexer"]

_LOG = structlog.get_logger(__name__)
_SETTINGS_KEYS = ("embedding_model", "chunk_tokens", "chunk_overlap")


@dataclass(slots=True)
class IndexReport:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    chunks: int = 0
    truncated: bool = False
    skipped: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Prepared:
    relative: str
    state: SourceState
    document: LoadedDocument | None


class Indexer:
    def __init__(
        self,
        root: Path,
        store: VectorStore,
        embedder: Embedder,
        settings: RagSettings,
        *,
        loaders: LoaderRegistry | None = None,
        executor: Executor | None = None,
    ):
        self._walker = FileWalker(
            root,
            include_hidden=settings.include_hidden,
            respect_gitignore=settings.respect_gitignore,
        )
        self._store = store
        self._embedder = embedder
        self._settings = settings
        self._loaders = loaders or LoaderRegistry.default()
        self._chunker = Chunker(settings.chunk_tokens, settings.chunk_overlap)
        self._executor = executor

    @property
    def root(self) -> Path:
        return self._walker.root

    def _signature(self) -> dict[str, str]:
        values = {
            "embedding_model": self._embedder.model_id,
            "chunk_tokens": str(self._settings.chunk_tokens),
            "chunk_overlap": str(self._settings.chunk_overlap),
        }
        return {key: values[key] for key in _SETTINGS_KEYS}

    def _reset_if_stale(self) -> None:
        signature = self._signature()
        if any(self._store.get_meta(key) != value for key, value in signature.items()):
            self._store.clear()
            for key, value in signature.items():
                self._store.set_meta(key, value)

    def _list_files(self) -> list[Path]:
        return [
            path
            for path in self._walker.walk(self._settings.max_files)
            if self._loaders.for_path(path)
        ]

    def _prepare(self, path: Path, known: SourceState | None) -> _Prepared:
        stat = path.stat()
        relative = path.relative_to(self.root).as_posix()
        if known is not None and known.size == stat.st_size and known.mtime_ns == stat.st_mtime_ns:
            return _Prepared(relative, known, None)
        fingerprint = hash_file(path).hexdigest()
        state = SourceState(fingerprint, stat.st_size, stat.st_mtime_ns)
        if known is not None and known.fingerprint == fingerprint:
            return _Prepared(relative, state, None)
        loader = self._loaders.for_path(path)
        if loader is None:
            raise UnsupportedDocumentError(f"No loader for {path.name}.")
        return _Prepared(relative, state, loader.load(path, self._settings.max_file_bytes))

    async def _store_document(self, prepared: _Prepared, document: LoadedDocument) -> int:
        chunks = self._chunker.chunk(document)
        vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        stored = [
            StoredChunk(chunk.text, chunk.start_line, chunk.end_line, chunk.page, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await run_blocking(
            self._executor, self._store.replace_source, prepared.relative, prepared.state, stored
        )
        return len(stored)

    async def _index_file(
        self, path: Path, known: dict[str, SourceState], report: IndexReport
    ) -> None:
        relative = path.relative_to(self.root).as_posix()
        previous = known.get(relative)
        try:
            prepared = await run_blocking(self._executor, self._prepare, path, previous)
        except (UnsupportedDocumentError, OSError) as error:
            reason = error.message if isinstance(error, UnsupportedDocumentError) else "unreadable"
            report.skipped.append((relative, reason))
            if previous is not None:
                await run_blocking(self._executor, self._store.delete_source, relative)
            return
        document = prepared.document
        if document is None:
            report.unchanged += 1
            if prepared.state != previous:
                await run_blocking(
                    self._executor, self._store.replace_source_state, relative, prepared.state
                )
            return
        report.chunks += await self._store_document(prepared, document)
        if previous is None:
            report.added += 1
        else:
            report.updated += 1

    async def run(self) -> IndexReport:
        await run_blocking(self._executor, self._reset_if_stale)
        files = await run_blocking(self._executor, self._list_files)
        known = await run_blocking(self._executor, self._store.sources)
        report = IndexReport(truncated=self._walker.truncated)
        for path in files:
            await self._index_file(path, known, report)
        present = {path.relative_to(self.root).as_posix() for path in files}
        for relative in sorted(set(known) - present):
            await run_blocking(self._executor, self._store.delete_source, relative)
            report.removed += 1
        _LOG.info(
            "rag_indexed",
            added=report.added,
            updated=report.updated,
            removed=report.removed,
            unchanged=report.unchanged,
            skipped=len(report.skipped),
        )
        return report
