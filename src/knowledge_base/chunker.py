from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from .models import Chunk, ParsedSection


class WordChunker:
    """Transparent word-based chunking suitable for the learning prototype."""

    def __init__(self, size: int = 350, overlap: int = 50) -> None:
        if size < 20:
            raise ValueError("size must be at least 20 words")
        if not 0 <= overlap < size:
            raise ValueError("overlap must be smaller than size")
        self.size = size
        self.overlap = overlap

    def chunk_sections(self, sections: Iterable[ParsedSection], source_hash: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        chunk_index = 0
        for section in sections:
            words = re.findall(r"\S+", section.text)
            if not words:
                continue
            start = 0
            while start < len(words):
                end = min(start + self.size, len(words))
                text = " ".join(words[start:end])
                stable_key = (
                    f"{section.source_path.resolve()}|{source_hash}|{section.location}|{chunk_index}|{text}"
                )
                chunk_id = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=text,
                        source_path=str(section.source_path.resolve()),
                        source_hash=source_hash,
                        location=section.location,
                        chunk_index=chunk_index,
                        metadata=dict(section.metadata),
                    )
                )
                chunk_index += 1
                if end >= len(words):
                    break
                start = end - self.overlap
        return chunks

