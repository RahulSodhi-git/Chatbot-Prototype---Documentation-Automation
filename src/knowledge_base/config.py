from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_EXTENSIONS = frozenset(
    {
        ".txt", ".md", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
        ".xml", ".html", ".htm", ".pdf", ".docx", ".xlsx", ".pptx", ".ipynb",
        ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
        ".cs", ".go", ".rs", ".sql", ".sh", ".ps1", ".bat", ".toml", ".ini",
        ".cfg", ".properties", ".log", ".png", ".jpg", ".jpeg", ".tif", ".tiff",
    }
)

DEFAULT_EXCLUDED_DIRECTORIES = frozenset(
    {
        "$recycle.bin", "system volume information", "windows", "program files",
        "program files (x86)", "programdata", "appdata", ".git", ".venv", "venv",
        "node_modules", "__pycache__", ".cache", ".idea", ".vscode", "dist", "build",
    }
)

DEFAULT_EXCLUDED_FILENAMES = frozenset(
    {
        ".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
        "credentials.json", "secrets.json", "passwords.txt",
    }
)


@dataclass(slots=True)
class KnowledgeConfig:
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    collection_name: str = "document_knowledge_bge_small_en_v1_5"
    database_path: Path = Path("data/chroma")
    chunk_size_words: int = 350
    chunk_overlap_words: int = 50
    maximum_file_bytes: int = 50 * 1024 * 1024
    maximum_files: int = 100_000
    batch_size: int = 64
    allowed_extensions: frozenset[str] = field(default_factory=lambda: DEFAULT_EXTENSIONS)
    excluded_directories: frozenset[str] = field(
        default_factory=lambda: DEFAULT_EXCLUDED_DIRECTORIES
    )
    excluded_filenames: frozenset[str] = field(default_factory=lambda: DEFAULT_EXCLUDED_FILENAMES)

    def __post_init__(self) -> None:
        if self.chunk_size_words < 20:
            raise ValueError("chunk_size_words must be at least 20")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")
        if self.maximum_file_bytes <= 0 or self.maximum_files <= 0:
            raise ValueError("file limits must be positive")

