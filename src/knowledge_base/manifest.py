from __future__ import annotations

import sqlite3
from pathlib import Path


class IndexManifest:
    """Tracks indexed file hashes without storing source document content."""

    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                source_path TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source_path, embedding_model)
            )
            """
        )
        self._connection.commit()

    def unchanged(self, source_path: str, embedding_model: str, source_hash: str) -> bool:
        row = self._connection.execute(
            "SELECT source_hash FROM indexed_files WHERE source_path = ? AND embedding_model = ?",
            (source_path, embedding_model),
        ).fetchone()
        return bool(row and row[0] == source_hash)

    def record(
        self, source_path: str, embedding_model: str, source_hash: str, chunk_count: int
    ) -> None:
        self._connection.execute(
            """
            INSERT INTO indexed_files (source_path, embedding_model, source_hash, chunk_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(source_path, embedding_model) DO UPDATE SET
                source_hash = excluded.source_hash,
                chunk_count = excluded.chunk_count,
                indexed_at = CURRENT_TIMESTAMP
            """,
            (source_path, embedding_model, source_hash, chunk_count),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "IndexManifest":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

