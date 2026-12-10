from pathlib import Path

from knowledge_base.chunker import WordChunker
from knowledge_base.models import ParsedSection


def test_chunker_creates_overlapping_chunks() -> None:
    words = [f"word{number}" for number in range(45)]
    section = ParsedSection(" ".join(words), Path("notes.txt"), "file")

    chunks = WordChunker(size=20, overlap=5).chunk_sections([section], "hash")

    assert len(chunks) == 3
    assert chunks[0].text.split()[-5:] == chunks[1].text.split()[:5]
    assert chunks[1].text.split()[-5:] == chunks[2].text.split()[:5]
    assert len({chunk.id for chunk in chunks}) == 3


def test_chunker_rejects_invalid_overlap() -> None:
    try:
        WordChunker(size=20, overlap=20)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

