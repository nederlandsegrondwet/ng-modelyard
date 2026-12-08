from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, ClassVar, Final, Literal

from modelyard.exceptions import KnowledgeBaseError, OptionalDependencyError

__all__ = [
    "CodeLoader",
    "DocumentLoader",
    "HtmlLoader",
    "LoadedDocument",
    "LoaderRegistry",
    "MarkdownLoader",
    "PdfLoader",
    "Section",
    "TextLoader",
    "UnsupportedDocumentError",
]

DocumentKind = Literal["prose", "code"]

_BINARY_SNIFF_BYTES: Final = 8192
_MAX_PDF_PAGES: Final = 2000
_CODE_LANGUAGES: Final = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".m": "objective-c",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".r": "r",
    ".lua": "lua",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".clj": "clojure",
    ".vue": "vue",
    ".svelte": "svelte",
    ".css": "css",
    ".scss": "scss",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".xml": "xml",
    ".proto": "protobuf",
    ".tf": "hcl",
    ".dockerfile": "dockerfile",
    ".ini": "ini",
    ".cfg": "ini",
}


class UnsupportedDocumentError(KnowledgeBaseError):
    pass


@dataclass(frozen=True, slots=True)
class Section:
    text: str
    start_line: int = 1
    page: int | None = None


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    path: Path
    kind: DocumentKind
    sections: list[Section]
    language: str | None = None


def read_text(path: Path, max_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        raise UnsupportedDocumentError(f"{path.name} is larger than {max_bytes} bytes.")
    data = path.read_bytes()
    if b"\x00" in data[:_BINARY_SNIFF_BYTES]:
        raise UnsupportedDocumentError(f"{path.name} looks like a binary file.")
    return data.decode("utf-8", errors="replace").removeprefix("﻿")


class DocumentLoader(ABC):
    extensions: ClassVar[frozenset[str]] = frozenset()

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    @abstractmethod
    def load(self, path: Path, max_bytes: int) -> LoadedDocument: ...


class TextLoader(DocumentLoader):
    extensions = frozenset({".txt", ".text", ".rst", ".adoc", ".org", ".csv", ".tsv", ".log"})

    def load(self, path: Path, max_bytes: int) -> LoadedDocument:
        return LoadedDocument(path, "prose", [Section(read_text(path, max_bytes))])


class MarkdownLoader(DocumentLoader):
    extensions = frozenset({".md", ".markdown", ".mdx", ".mdown"})

    def load(self, path: Path, max_bytes: int) -> LoadedDocument:
        return LoadedDocument(path, "prose", [Section(read_text(path, max_bytes))], "markdown")


class CodeLoader(DocumentLoader):
    extensions = frozenset(_CODE_LANGUAGES)

    def load(self, path: Path, max_bytes: int) -> LoadedDocument:
        language = _CODE_LANGUAGES[path.suffix.lower()]
        return LoadedDocument(path, "code", [Section(read_text(path, max_bytes))], language)


class _TextExtractor(HTMLParser):
    _SKIPPED: ClassVar[frozenset[str]] = frozenset(
        {"script", "style", "noscript", "template", "svg", "head"}
    )
    _BLOCKS: ClassVar[frozenset[str]] = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "ul",
            "ol",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "tr",
            "table",
            "section",
            "article",
            "header",
            "footer",
            "pre",
            "blockquote",
            "hr",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        if tag in self._SKIPPED:
            self._skip_depth += 1
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIPPED and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCKS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        collapsed: list[str] = []
        for line in lines:
            if line or (collapsed and collapsed[-1]):
                collapsed.append(line)
        return "\n".join(collapsed).strip()


class HtmlLoader(DocumentLoader):
    extensions = frozenset({".html", ".htm", ".xhtml"})

    def load(self, path: Path, max_bytes: int) -> LoadedDocument:
        extractor = _TextExtractor()
        extractor.feed(read_text(path, max_bytes))
        extractor.close()
        return LoadedDocument(path, "prose", [Section(extractor.text())])


def _pdf_reader(path: Path) -> Any:
    try:
        from pypdf import PdfReader  # noqa: PLC0415
        from pypdf.errors import PyPdfError  # noqa: PLC0415
    except ImportError as error:
        raise OptionalDependencyError("pypdf", "rag") from error
    try:
        reader = PdfReader(path, strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocumentError(f"{path.name} is encrypted.")
    except PyPdfError as error:
        raise UnsupportedDocumentError(f"{path.name} could not be parsed as PDF.") from error
    return reader


class PdfLoader(DocumentLoader):
    extensions = frozenset({".pdf"})

    def load(self, path: Path, max_bytes: int) -> LoadedDocument:
        if path.stat().st_size > max_bytes:
            raise UnsupportedDocumentError(f"{path.name} is larger than {max_bytes} bytes.")
        reader = _pdf_reader(path)
        sections: list[Section] = []
        try:
            for number, page in enumerate(reader.pages, start=1):
                if number > _MAX_PDF_PAGES:
                    break
                text = page.extract_text() or ""
                if text.strip():
                    sections.append(Section(text, start_line=1, page=number))
        except Exception as error:
            raise UnsupportedDocumentError(
                f"Text could not be extracted from {path.name}."
            ) from error
        return LoadedDocument(path, "prose", sections)


class LoaderRegistry:
    def __init__(self, loaders: Iterable[DocumentLoader] = ()):
        self._loaders: list[DocumentLoader] = []
        for loader in loaders:
            self.register(loader)

    @classmethod
    def default(cls) -> LoaderRegistry:
        return cls([MarkdownLoader(), TextLoader(), HtmlLoader(), PdfLoader(), CodeLoader()])

    def register(self, loader: DocumentLoader) -> None:
        self._loaders.insert(0, loader)

    def for_path(self, path: Path) -> DocumentLoader | None:
        return next((loader for loader in self._loaders if loader.supports(path)), None)

    @property
    def extensions(self) -> frozenset[str]:
        return frozenset(extension for loader in self._loaders for extension in loader.extensions)
