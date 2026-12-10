from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """A meaningful unit extracted from a source file."""

    text: str
    source_path: Path
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A searchable text chunk and its source information."""

    id: str
    text: str
    source_path: str
    source_hash: str
    location: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def vector_metadata(self) -> dict[str, str | int | float | bool]:
        values: dict[str, str | int | float | bool] = {
            "source_path": self.source_path,
            "source_hash": self.source_hash,
            "location": self.location,
            "chunk_index": self.chunk_index,
        }
        for key, value in self.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                values[key] = value
        return values


@dataclass(frozen=True, slots=True)
class SearchResult:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]

