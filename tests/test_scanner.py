from pathlib import Path

from knowledge_base.config import KnowledgeConfig
from knowledge_base.scanner import DocumentScanner


def test_scanner_includes_documents_and_excludes_secrets(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=value", encoding="utf-8")
    (tmp_path / "program.exe").write_bytes(b"not executable")
    ignored = tmp_path / ".git"
    ignored.mkdir()
    (ignored / "internal.md").write_text("ignored", encoding="utf-8")

    paths = list(DocumentScanner(KnowledgeConfig()).scan(tmp_path))

    assert paths == [tmp_path / "notes.txt"]

