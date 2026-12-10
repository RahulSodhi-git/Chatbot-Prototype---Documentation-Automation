from knowledge_base.embeddings import HashingEmbedder
from knowledge_base.models import Chunk
from knowledge_base.vectorstores import InMemoryVectorStore


def _chunk(item_id: str, text: str) -> Chunk:
    return Chunk(item_id, text, "notes.txt", "hash", "file", 0)


def test_search_returns_semantically_overlapping_text() -> None:
    embedder = HashingEmbedder(64)
    store = InMemoryVectorStore(embedder.dimensions)
    chunks = [
        _chunk("python", "python programming language functions classes"),
        _chunk("leave", "employee annual leave vacation policy days"),
    ]
    store.upsert(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))

    result = store.search(embedder.embed_query("annual vacation leave"), limit=1)

    assert result[0].id == "leave"
    assert result[0].score > 0


def test_store_rejects_wrong_vector_size() -> None:
    store = InMemoryVectorStore(4)
    try:
        store.search([1.0, 2.0], limit=1)
    except ValueError as exc:
        assert "dimensions" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

