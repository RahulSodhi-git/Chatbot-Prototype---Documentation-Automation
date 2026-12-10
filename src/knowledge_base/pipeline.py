from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .chunker import WordChunker
from .config import KnowledgeConfig
from .embeddings import EmbeddingProvider
from .manifest import IndexManifest
from .models import SearchResult
from .parsers import ParserError, ParserRegistry
from .scanner import DocumentScanner
from .vectorstores import VectorStore


@dataclass(slots=True)
class IndexReport:
    discovered: int = 0
    indexed: int = 0
    skipped_unchanged: int = 0
    failed: int = 0
    chunks: int = 0


class KnowledgePipeline:
    """Coordinates safe scanning, parsing, chunking, embedding, and storage."""

    def __init__(
        self,
        config: KnowledgeConfig,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.vector_store = vector_store
        self.scanner = DocumentScanner(config)
        self.parsers = ParserRegistry()
        self.chunker = WordChunker(config.chunk_size_words, config.chunk_overlap_words)
        self.progress = progress or (lambda _: None)

    def index(self, roots: Sequence[Path], force: bool = False) -> IndexReport:
        report = IndexReport()
        manifest_path = self.config.database_path / "index_manifest.sqlite3"
        seen: set[str] = set()
        with IndexManifest(manifest_path) as manifest:
            for path in self._discover_unique(roots):
                report.discovered += 1
                source_path = str(path.resolve())
                if source_path in seen:
                    continue
                seen.add(source_path)
                try:
                    source_hash = _sha256_file(path)
                    if not force and manifest.unchanged(
                        source_path, self.embedder.name, source_hash
                    ):
                        report.skipped_unchanged += 1
                        self.progress(f"unchanged: {source_path}")
                        continue

                    sections = self.parsers.parse(path)
                    chunks = self.chunker.chunk_sections(sections, source_hash)
                    if not chunks:
                        self.progress(f"no text: {source_path}")
                        continue

                    self.vector_store.delete_source(source_path)
                    for batch in _batched(chunks, self.config.batch_size):
                        embeddings = self.embedder.embed_documents([chunk.text for chunk in batch])
                        self.vector_store.upsert(batch, embeddings)

                    manifest.record(
                        source_path, self.embedder.name, source_hash, len(chunks)
                    )
                    report.indexed += 1
                    report.chunks += len(chunks)
                    self.progress(f"indexed: {source_path} ({len(chunks)} chunks)")
                except (OSError, ParserError, RuntimeError, ValueError) as exc:
                    report.failed += 1
                    self.progress(f"failed: {source_path} ({exc})")
        return report

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        query_vector = self.embedder.embed_query(query)
        return self.vector_store.search(query_vector, limit=limit)

    def _discover_unique(self, roots: Sequence[Path]) -> Iterable[Path]:
        discovered: set[Path] = set()
        for root in roots:
            for path in self.scanner.scan(root):
                resolved = path.resolve()
                if resolved not in discovered:
                    discovered.add(resolved)
                    yield resolved


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _batched(items: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]

