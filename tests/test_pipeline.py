from pathlib import Path

from knowledge_base.config import KnowledgeConfig
from knowledge_base.embeddings import HashingEmbedder
from knowledge_base.pipeline import KnowledgePipeline
from knowledge_base.vectorstores import InMemoryVectorStore


def test_pipeline_indexes_searches_and_skips_unchanged_file(tmp_path: Path) -> None:
    document = tmp_path / "policy.txt"
    document.write_text(
        "Employees receive twenty five days annual vacation leave. " * 10,
        encoding="utf-8",
    )
    embedder = HashingEmbedder(64)
    store = InMemoryVectorStore(embedder.dimensions)
    config = KnowledgeConfig(
        database_path=tmp_path / "database",
        chunk_size_words=20,
        chunk_overlap_words=5,
    )
    pipeline = KnowledgePipeline(config, embedder, store)

    first = pipeline.index([document])
    second = pipeline.index([document])
    results = pipeline.search("annual vacation leave", limit=2)

    assert first.indexed == 1
    assert first.chunks > 1
    assert second.skipped_unchanged == 1
    assert results
    assert results[0].metadata["source_path"] == str(document.resolve())

