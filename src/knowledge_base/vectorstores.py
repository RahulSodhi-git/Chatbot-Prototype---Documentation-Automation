from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .models import Chunk, SearchResult


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: Sequence[float], limit: int = 5) -> list[SearchResult]:
        raise NotImplementedError

    @abstractmethod
    def delete_source(self, source_path: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    """Small exact cosine-search store used in tests and demonstrations."""

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions
        self._items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            values = list(embedding)
            self._validate(values)
            self._items[chunk.id] = (chunk, values)

    def search(self, query: Sequence[float], limit: int = 5) -> list[SearchResult]:
        values = list(query)
        self._validate(values)
        ranked = sorted(
            (
                SearchResult(
                    id=chunk.id,
                    text=chunk.text,
                    score=_cosine(values, embedding),
                    metadata=chunk.vector_metadata(),
                )
                for chunk, embedding in self._items.values()
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        return ranked[: max(limit, 0)]

    def delete_source(self, source_path: str) -> None:
        self._items = {
            item_id: item
            for item_id, item in self._items.items()
            if item[0].source_path != source_path
        }

    def count(self) -> int:
        return len(self._items)

    def _validate(self, vector: Sequence[float]) -> None:
        if len(vector) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, received {len(vector)}")


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store with source metadata."""

    def __init__(self, path: Path, collection_name: str, dimensions: int) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install chromadb to use ChromaVectorStore") from exc
        self.dimensions = dimensions
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "embedding_dimensions": dimensions},
        )
        existing_dimension = self._collection.metadata.get("embedding_dimensions")
        if existing_dimension is not None and int(existing_dimension) != dimensions:
            raise ValueError(
                f"Collection expects {existing_dimension} dimensions, embedder produces {dimensions}"
            )

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        vectors = [list(vector) for vector in embeddings]
        for vector in vectors:
            self._validate(vector)
        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=vectors,
            metadatas=[chunk.vector_metadata() for chunk in chunks],
        )

    def search(self, query: Sequence[float], limit: int = 5) -> list[SearchResult]:
        vector = list(query)
        self._validate(vector)
        if limit <= 0 or self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=min(limit, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            SearchResult(
                id=item_id,
                text=document or "",
                score=1.0 - float(distance),
                metadata=metadata or {},
            )
            for item_id, document, metadata, distance in zip(
                ids, documents, metadatas, distances, strict=True
            )
        ]

    def delete_source(self, source_path: str) -> None:
        self._collection.delete(where={"source_path": source_path})

    def count(self) -> int:
        return int(self._collection.count())

    def _validate(self, vector: Sequence[float]) -> None:
        if len(vector) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, received {len(vector)}")


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)

