from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from modelyard.rag.loaders import LoadedDocument, Section
from modelyard.utils.tokens import estimate_tokens

__all__ = ["Chunk", "Chunker"]

TokenCounter = Callable[[str], int]

_CODE_BOUNDARY: Final = re.compile(
    r"^(?:@|async\s+def\b|def\b|class\b|function\b|func\b|fn\b|pub\s|impl\b|struct\b|enum\b|"
    r"interface\b|type\b|export\b|public\b|private\b|protected\b|module\b|package\b|namespace\b|"
    r"#\s|##\s|[A-Za-z_][\w.]*\s*[:=]\s*(?:function|\(|async))"
)
_HEADING: Final = re.compile(r"^#{1,6}\s")
_CHARS_PER_TOKEN: Final = 4


@dataclass(frozen=True, slots=True)
class Chunk:
    text: str
    start_line: int
    end_line: int
    page: int | None = None


@dataclass(frozen=True, slots=True)
class _Unit:
    lines: tuple[str, ...]
    start_line: int
    page: int | None
    tokens: int

    @property
    def end_line(self) -> int:
        return self.start_line + max(len(self.lines) - 1, 0)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _prose_breaks(lines: Sequence[str]) -> Iterator[int]:
    for index, line in enumerate(lines):
        if index and (not line.strip() or _HEADING.match(line)):
            yield index


def _code_breaks(lines: Sequence[str]) -> Iterator[int]:
    for index, line in enumerate(lines):
        if not index:
            continue
        previous_blank = not lines[index - 1].strip()
        if _CODE_BOUNDARY.match(line) or (
            previous_blank and line[:1] not in ("", " ", "\t", ")", "}", "]")
        ):
            yield index


class Chunker:
    def __init__(
        self, chunk_tokens: int, overlap_tokens: int, count_tokens: TokenCounter = estimate_tokens
    ):
        if chunk_tokens < 1 or not 0 <= overlap_tokens < chunk_tokens:
            raise ValueError("overlap must be smaller than the chunk size")
        self._size = chunk_tokens
        self._overlap = overlap_tokens
        self._count = count_tokens

    def _unit(self, lines: Sequence[str], start_line: int, page: int | None) -> _Unit:
        return _Unit(tuple(lines), start_line, page, self._count("\n".join(lines)))

    def _split_section(self, section: Section, code: bool) -> list[_Unit]:
        lines = section.text.splitlines()
        breaks = [0, *(_code_breaks(lines) if code else _prose_breaks(lines)), len(lines)]
        units: list[_Unit] = []
        for start, end in itertools.pairwise(breaks):
            first = start
            while first < end and not lines[first].strip():
                first += 1
            block = lines[first:end]
            if any(line.strip() for line in block):
                units.extend(self._fit(self._unit(block, section.start_line + first, section.page)))
        return units

    def _fit(self, unit: _Unit) -> list[_Unit]:
        if unit.tokens <= self._size:
            return [unit]
        if len(unit.lines) > 1:
            pieces: list[_Unit] = []
            for offset, line in enumerate(unit.lines):
                pieces.extend(self._fit(self._unit([line], unit.start_line + offset, unit.page)))
            return pieces
        width = self._size * _CHARS_PER_TOKEN
        text = unit.lines[0] if unit.lines else ""
        return [
            self._unit([text[start : start + width]], unit.start_line, unit.page)
            for start in range(0, len(text), width)
        ]

    def _overlap_tail(self, units: Sequence[_Unit]) -> list[_Unit]:
        tail: list[_Unit] = []
        total = 0
        for unit in reversed(units):
            if total + unit.tokens > self._overlap:
                break
            tail.insert(0, unit)
            total += unit.tokens
        return tail

    @staticmethod
    def _emit(units: Sequence[_Unit]) -> Chunk:
        return Chunk(
            text="\n".join(unit.text for unit in units).strip(),
            start_line=units[0].start_line,
            end_line=units[-1].end_line,
            page=units[0].page,
        )

    def _pack(self, units: Sequence[_Unit]) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[_Unit] = []
        total = 0
        for unit in units:
            page_changed = bool(current) and current[-1].page != unit.page
            if current and (total + unit.tokens > self._size or page_changed):
                chunks.append(self._emit(current))
                current = [] if page_changed else self._overlap_tail(current)
                total = sum(item.tokens for item in current)
                if total + unit.tokens > self._size:
                    current, total = [], 0
            current.append(unit)
            total += unit.tokens
        if current:
            chunks.append(self._emit(current))
        return chunks

    def chunk(self, document: LoadedDocument) -> list[Chunk]:
        code = document.kind == "code"
        units = [
            unit for section in document.sections for unit in self._split_section(section, code)
        ]
        return [chunk for chunk in self._pack(units) if chunk.text]
