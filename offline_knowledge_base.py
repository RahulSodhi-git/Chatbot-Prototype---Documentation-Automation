"""Part 1: a complete offline document-to-vector knowledge system in one file.

Default mode uses:
  - only Python's standard library,
  - a local hashing embedding model,
  - a local SQLite vector bank,
  - no API, server, LangChain, LangGraph, Ollama, or internet connection.

For real semantic embeddings, point --model at a Sentence Transformers model
already stored on the laptop and choose --embedder sentence-transformers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


# ---------------------------------------------------------------------------
# 1. Configuration and data objects
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
    ".xml", ".html", ".htm", ".pdf", ".docx", ".xlsx", ".pptx", ".ipynb",
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".sql", ".sh", ".ps1", ".bat", ".toml", ".ini", ".cfg",
    ".properties", ".log", ".png", ".jpg", ".jpeg", ".tif", ".tiff",
}

EXCLUDED_DIRECTORIES = {
    "$recycle.bin", "system volume information", "windows", "program files",
    "program files (x86)", "programdata", "appdata", ".git", ".venv", "venv",
    "node_modules", "__pycache__", ".cache", ".idea", ".vscode", "dist", "build",
}

EXCLUDED_FILENAMES = {
    ".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
    "credentials.json", "secrets.json", "passwords.txt",
}

PLAIN_TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".xml", ".yaml", ".yml", ".py", ".js", ".jsx",
    ".ts", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs",
    ".sql", ".sh", ".ps1", ".bat", ".toml", ".ini", ".cfg", ".properties", ".log",
}


@dataclass
class Settings:
    database: Path = Path("data/offline_knowledge.sqlite3")
    vector_size: int = 384
    chunk_size_words: int = 350
    chunk_overlap_words: int = 50
    maximum_file_mb: int = 50
    maximum_files: int = 100_000
    embedder: str = "hashing"
    model: str = "BAAI/bge-small-en-v1.5"

    def validate(self) -> None:
        if self.vector_size < 8:
            raise ValueError("vector_size must be at least 8")
        if self.chunk_size_words < 20:
            raise ValueError("chunk_size_words must be at least 20")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be smaller than chunk_size_words")


@dataclass
class Section:
    text: str
    source_path: Path
    location: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    text: str
    source_path: str
    source_hash: str
    location: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    text: str
    score: float
    source_path: str
    location: str
    chunk_index: int
    metadata: dict[str, Any]


@dataclass
class IndexReport:
    discovered: int = 0
    indexed: int = 0
    unchanged: int = 0
    failed: int = 0
    chunks: int = 0


# ---------------------------------------------------------------------------
# 2. Safe file scanning
# ---------------------------------------------------------------------------

def scan_documents(roots: Sequence[Path], settings: Settings) -> Iterator[Path]:
    """Find supported files without following symlinks or changing sources."""
    seen: set[Path] = set()
    yielded = 0
    maximum_bytes = settings.maximum_file_mb * 1024 * 1024

    for supplied_root in roots:
        root = supplied_root.expanduser().resolve()
        if not root.exists():
            print(f"Missing path: {root}", file=sys.stderr)
            continue

        candidates: Iterable[Path]
        if root.is_file():
            candidates = [root]
        else:
            candidates = _walk_files(root)

        for path in candidates:
            try:
                resolved = path.resolve()
                if resolved in seen or path.is_symlink() or not path.is_file():
                    continue
                if path.name.casefold() in EXCLUDED_FILENAMES:
                    continue
                if path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
                    continue
                if path.stat().st_size > maximum_bytes:
                    continue
            except OSError:
                continue

            seen.add(resolved)
            yield resolved
            yielded += 1
            if yielded >= settings.maximum_files:
                return


def _walk_files(root: Path) -> Iterator[Path]:
    for current, directories, filenames in os.walk(root, followlinks=False):
        directories[:] = sorted(
            name
            for name in directories
            if name.casefold() not in EXCLUDED_DIRECTORIES
            and not (Path(current) / name).is_symlink()
        )
        for filename in sorted(filenames):
            yield Path(current) / filename


# ---------------------------------------------------------------------------
# 3. Document parsing
# ---------------------------------------------------------------------------

def parse_document(path: Path) -> list[Section]:
    """Extract text and source locations from one supported file."""
    suffix = path.suffix.casefold()

    if suffix in PLAIN_TEXT_EXTENSIONS:
        return [Section(_read_text(path), path, "file")]
    if suffix in {".csv", ".tsv"}:
        return _parse_delimited(path)
    if suffix in {".json", ".jsonl"}:
        return _parse_json(path)
    if suffix == ".ipynb":
        return _parse_notebook(path)
    if suffix in {".html", ".htm"}:
        return _parse_html(path)
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".xlsx":
        return _parse_xlsx(path)
    if suffix == ".pptx":
        return _parse_pptx(path)
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        return _parse_image_ocr(path)

    raise ValueError(f"No parser for {suffix}")


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252"):
        try:
            return _clean_text(path.read_text(encoding=encoding))
        except UnicodeError:
            continue
    return _clean_text(path.read_text(encoding="utf-8", errors="replace"))


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_delimited(path: Path) -> list[Section]:
    delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
    sections = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row_number, row in enumerate(csv.reader(handle, delimiter=delimiter), start=1):
            text = " | ".join(cell.strip() for cell in row if cell.strip())
            if text:
                sections.append(Section(text, path, f"row {row_number}", {"row": row_number}))
    return sections


def _parse_json(path: Path) -> list[Section]:
    if path.suffix.casefold() == ".jsonl":
        sections = []
        for line_number, line in enumerate(_read_text(path).splitlines(), start=1):
            if line.strip():
                sections.append(Section(line.strip(), path, f"line {line_number}"))
        return sections

    value = json.loads(_read_text(path))
    sections: list[Section] = []

    def visit(item: Any, location: str) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                visit(child, f"{location}.{key}")
        elif isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f"{location}[{index}]")
        else:
            sections.append(Section(f"{location}: {item}", path, location))

    visit(value, "root")
    return sections


def _parse_notebook(path: Path) -> list[Section]:
    notebook = json.loads(_read_text(path))
    sections = []
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else str(source)
        if text.strip():
            cell_type = str(cell.get("cell_type", "unknown"))
            sections.append(
                Section(_clean_text(text), path, f"cell {number}", {"cell_type": cell_type})
            )
    return sections


class _HtmlExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self.ignored_depth += 1
        elif tag in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self.ignored_depth:
            self.ignored_depth -= 1
        elif tag in {"p", "div", "section", "article", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth:
            self.parts.append(data)


def _parse_html(path: Path) -> list[Section]:
    parser = _HtmlExtractor()
    parser.feed(_read_text(path))
    text = _clean_text(" ".join(parser.parts))
    return [Section(text, path, "page")] if text else []


def _parse_pdf(path: Path) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support needs: pip install pypdf") from exc

    sections = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            sections.append(Section(text, path, f"page {page_number}", {"page": page_number}))
    return sections


def _parse_docx(path: Path) -> list[Section]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("Word support needs: pip install python-docx") from exc

    document = Document(str(path))
    sections = []
    for number, paragraph in enumerate(document.paragraphs, start=1):
        text = _clean_text(paragraph.text)
        if text:
            sections.append(Section(text, path, f"paragraph {number}"))
    for number, table in enumerate(document.tables, start=1):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        text = _clean_text("\n".join(rows))
        if text:
            sections.append(Section(text, path, f"table {number}"))
    return sections


def _parse_xlsx(path: Path) -> list[Section]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Excel support needs: pip install openpyxl") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    sections = []
    try:
        for sheet in workbook.worksheets:
            for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                values = [str(value).strip() for value in row if value not in (None, "")]
                if values:
                    sections.append(
                        Section(
                            " | ".join(values),
                            path,
                            f"sheet {sheet.title}, row {row_number}",
                            {"sheet": sheet.title, "row": row_number},
                        )
                    )
    finally:
        workbook.close()
    return sections


def _parse_pptx(path: Path) -> list[Section]:
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError("PowerPoint support needs: pip install python-pptx") from exc

    sections = []
    for slide_number, slide in enumerate(Presentation(str(path)).slides, start=1):
        text = _clean_text(
            "\n".join(
                shape.text
                for shape in slide.shapes
                if hasattr(shape, "text") and shape.text.strip()
            )
        )
        if text:
            sections.append(
                Section(text, path, f"slide {slide_number}", {"slide": slide_number})
            )
    return sections


def _parse_image_ocr(path: Path) -> list[Section]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Image OCR needs Pillow, pytesseract, and local Tesseract software"
        ) from exc

    with Image.open(path) as image:
        text = _clean_text(pytesseract.image_to_string(image))
    return [Section(text, path, "image OCR")] if text else []


# ---------------------------------------------------------------------------
# 4. Chunking
# ---------------------------------------------------------------------------

def chunk_sections(
    sections: Sequence[Section],
    source_hash: str,
    size: int,
    overlap: int,
) -> list[Chunk]:
    """Turn extracted sections into overlapping pieces of text."""
    chunks = []
    chunk_index = 0

    for section in sections:
        words = re.findall(r"\S+", section.text)
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            text = " ".join(words[start:end])
            identity = (
                f"{section.source_path.resolve()}|{source_hash}|"
                f"{section.location}|{chunk_index}|{text}"
            )
            chunks.append(
                Chunk(
                    id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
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
            start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# 5. Embedding models
# ---------------------------------------------------------------------------

class EmbeddingModel:
    name: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class HashingEmbedding(EmbeddingModel):
    """Fully offline educational embedding based on hashed word features.

    It is fast and useful for learning, but it does not understand meaning as
    well as a trained BGE, E5, Nomic, or MiniLM model.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.name = f"hashing-{dimensions}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[\w'-]+", text.casefold())

        # Add single words and adjacent word pairs. Word pairs add a little context.
        features = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:8], "little") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign

        return _normalize_vector(vector)


class SentenceTransformerEmbedding(EmbeddingModel):
    """A real local semantic embedding model loaded from the laptop."""

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install sentence-transformers before using this embedder"
            ) from exc

        self.name = model_name_or_path
        # local_files_only prevents an unexpected internet download.
        self.model = SentenceTransformer(
            model_name_or_path,
            device=device,
            local_files_only=True,
        )
        self.dimensions = int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 128,
        )
        return vectors.tolist()


def create_embedding_model(settings: Settings) -> EmbeddingModel:
    if settings.embedder == "hashing":
        return HashingEmbedding(settings.vector_size)
    if settings.embedder == "sentence-transformers":
        return SentenceTransformerEmbedding(settings.model, device="cpu")
    raise ValueError(f"Unknown embedder: {settings.embedder}")


def _normalize_vector(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Vector sizes differ: {len(left)} and {len(right)}")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


# ---------------------------------------------------------------------------
# 6. Local SQLite vector bank
# ---------------------------------------------------------------------------

class SQLiteVectorBank:
    """Stores chunk text, metadata, and vectors in one local SQLite file."""

    def __init__(self, path: Path, embedder_name: str, dimensions: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.embedder_name = embedder_name
        self.dimensions = dimensions
        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                location TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                embedder_name TEXT NOT NULL,
                dimensions INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_source
            ON chunks(source_path, embedder_name);

            CREATE TABLE IF NOT EXISTS manifest (
                source_path TEXT NOT NULL,
                embedder_name TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source_path, embedder_name)
            );
            """
        )
        self.connection.commit()

    def unchanged(self, source_path: str, source_hash: str) -> bool:
        row = self.connection.execute(
            """
            SELECT source_hash FROM manifest
            WHERE source_path = ? AND embedder_name = ?
            """,
            (source_path, self.embedder_name),
        ).fetchone()
        return bool(row and row["source_hash"] == source_hash)

    def replace_source(
        self,
        source_path: str,
        source_hash: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ")

        with self.connection:
            self.connection.execute(
                "DELETE FROM chunks WHERE source_path = ? AND embedder_name = ?",
                (source_path, self.embedder_name),
            )
            self.connection.executemany(
                """
                INSERT INTO chunks (
                    id, source_path, source_hash, location, chunk_index, text,
                    metadata_json, embedding_json, embedder_name, dimensions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.id,
                        chunk.source_path,
                        chunk.source_hash,
                        chunk.location,
                        chunk.chunk_index,
                        chunk.text,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        json.dumps(list(vector)),
                        self.embedder_name,
                        self.dimensions,
                    )
                    for chunk, vector in zip(chunks, vectors)
                ],
            )
            self.connection.execute(
                """
                INSERT INTO manifest (
                    source_path, embedder_name, source_hash, chunk_count
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(source_path, embedder_name) DO UPDATE SET
                    source_hash = excluded.source_hash,
                    chunk_count = excluded.chunk_count,
                    indexed_at = CURRENT_TIMESTAMP
                """,
                (source_path, self.embedder_name, source_hash, len(chunks)),
            )

    def search(self, query_vector: Sequence[float], limit: int) -> list[SearchResult]:
        if len(query_vector) != self.dimensions:
            raise ValueError(
                f"Query has {len(query_vector)} dimensions; expected {self.dimensions}"
            )

        results = []
        rows = self.connection.execute(
            """
            SELECT text, source_path, location, chunk_index, metadata_json,
                   embedding_json, dimensions
            FROM chunks
            WHERE embedder_name = ?
            """,
            (self.embedder_name,),
        )
        for row in rows:
            if row["dimensions"] != self.dimensions:
                continue
            vector = json.loads(row["embedding_json"])
            results.append(
                SearchResult(
                    text=row["text"],
                    score=cosine_similarity(query_vector, vector),
                    source_path=row["source_path"],
                    location=row["location"],
                    chunk_index=row["chunk_index"],
                    metadata=json.loads(row["metadata_json"]),
                )
            )
        results.sort(key=lambda result: result.score, reverse=True)
        return results[: max(0, limit)]

    def statistics(self) -> dict[str, Any]:
        chunk_count = self.connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedder_name = ?",
            (self.embedder_name,),
        ).fetchone()[0]
        source_count = self.connection.execute(
            "SELECT COUNT(*) FROM manifest WHERE embedder_name = ?",
            (self.embedder_name,),
        ).fetchone()[0]
        return {
            "embedder": self.embedder_name,
            "dimensions": self.dimensions,
            "documents": source_count,
            "chunks": chunk_count,
        }

    def close(self) -> None:
        self.connection.close()


# ---------------------------------------------------------------------------
# 7. Complete indexing and retrieval system
# ---------------------------------------------------------------------------

class OfflineKnowledgeSystem:
    def __init__(self, settings: Settings) -> None:
        settings.validate()
        self.settings = settings
        self.embedding_model = create_embedding_model(settings)
        self.vector_bank = SQLiteVectorBank(
            settings.database,
            self.embedding_model.name,
            self.embedding_model.dimensions,
        )

    def index(self, roots: Sequence[Path], force: bool = False) -> IndexReport:
        report = IndexReport()

        for path in scan_documents(roots, self.settings):
            report.discovered += 1
            source_path = str(path.resolve())
            try:
                source_hash = _sha256_file(path)
                if not force and self.vector_bank.unchanged(source_path, source_hash):
                    report.unchanged += 1
                    print(f"Unchanged: {source_path}")
                    continue

                sections = [section for section in parse_document(path) if section.text.strip()]
                chunks = chunk_sections(
                    sections,
                    source_hash,
                    self.settings.chunk_size_words,
                    self.settings.chunk_overlap_words,
                )
                if not chunks:
                    print(f"No readable text: {source_path}")
                    continue

                vectors = self.embedding_model.embed_documents(
                    [chunk.text for chunk in chunks]
                )
                self.vector_bank.replace_source(
                    source_path,
                    source_hash,
                    chunks,
                    vectors,
                )
                report.indexed += 1
                report.chunks += len(chunks)
                print(f"Indexed: {source_path} ({len(chunks)} chunks)")
            except Exception as exc:
                report.failed += 1
                print(f"Failed: {source_path} ({exc})", file=sys.stderr)

        return report

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Search query cannot be empty")
        query_vector = self.embedding_model.embed_query(query)
        return self.vector_bank.search(query_vector, limit)

    def close(self) -> None:
        self.vector_bank.close()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 8. Command-line program
# ---------------------------------------------------------------------------

def build_command_line() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline document embeddings and local vector search in one Python file"
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    index = subcommands.add_parser("index", help="Index files or folders")
    index.add_argument("paths", nargs="+", type=Path)
    index.add_argument("--force", action="store_true")
    _add_common_options(index)

    search = subcommands.add_parser("search", help="Search indexed chunks")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    _add_common_options(search)

    status = subcommands.add_parser("status", help="Show local vector-bank statistics")
    _add_common_options(status)

    inspect = subcommands.add_parser("inspect", help="Extract a file without indexing it")
    inspect.add_argument("path", type=Path)

    subcommands.add_parser("self-test", help="Run the built-in offline test")
    return parser


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/offline_knowledge.sqlite3"),
    )
    parser.add_argument(
        "--embedder",
        choices=["hashing", "sentence-transformers"],
        default="hashing",
    )
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--vector-size", type=int, default=384)
    parser.add_argument("--chunk-size", type=int, default=350)
    parser.add_argument("--chunk-overlap", type=int, default=50)


def _settings_from_arguments(args: argparse.Namespace) -> Settings:
    return Settings(
        database=args.database,
        vector_size=args.vector_size,
        chunk_size_words=args.chunk_size,
        chunk_overlap_words=args.chunk_overlap,
        embedder=args.embedder,
        model=args.model,
    )


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        document = folder / "employee_policy.txt"
        document.write_text(
            "Employees receive twenty five days of annual vacation leave. "
            "Unused leave follows the human resources policy. " * 10,
            encoding="utf-8",
        )
        settings = Settings(
            database=folder / "test.sqlite3",
            vector_size=64,
            chunk_size_words=20,
            chunk_overlap_words=5,
        )
        system = OfflineKnowledgeSystem(settings)
        try:
            first = system.index([document])
            second = system.index([document])
            results = system.search("annual vacation leave", limit=1)
            assert first.indexed == 1
            assert first.chunks > 1
            assert second.unchanged == 1
            assert results
            assert results[0].source_path == str(document.resolve())
            assert results[0].score > 0
        finally:
            system.close()
    print("Self-test passed.")


def main(argv: list[str] | None = None) -> int:
    args = build_command_line().parse_args(argv)

    if args.command == "self-test":
        run_self_test()
        return 0

    if args.command == "inspect":
        sections = parse_document(args.path.expanduser().resolve())
        for section in sections:
            print(f"\n--- {section.location} ---\n{section.text}")
        print(f"\nExtracted {len(sections)} section(s).")
        return 0

    settings = _settings_from_arguments(args)
    system = OfflineKnowledgeSystem(settings)
    try:
        if args.command == "index":
            report = system.index(args.paths, force=args.force)
            print(json.dumps(asdict(report), indent=2))
            return 0 if report.failed == 0 else 2

        if args.command == "search":
            results = system.search(args.query, args.limit)
            print(json.dumps([asdict(result) for result in results], indent=2))
            return 0

        print(json.dumps(system.vector_bank.statistics(), indent=2))
        return 0
    finally:
        system.close()


if __name__ == "__main__":
    raise SystemExit(main())
