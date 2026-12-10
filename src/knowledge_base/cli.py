from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import KnowledgeConfig
from .embeddings import create_embedder
from .parsers import ParserRegistry
from .pipeline import KnowledgePipeline
from .vectorstores import ChromaVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index and search local document knowledge")
    subcommands = parser.add_subparsers(dest="command", required=True)

    index = subcommands.add_parser("index", help="Index files or folders")
    index.add_argument("paths", nargs="+", type=Path)
    _add_shared_options(index)
    index.add_argument("--force", action="store_true", help="Re-index unchanged documents")

    search = subcommands.add_parser("search", help="Search indexed document chunks")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    _add_shared_options(search)

    inspect = subcommands.add_parser("inspect", help="Extract and display a file without indexing")
    inspect.add_argument("path", type=Path)
    return parser


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, default=Path("data/chroma"))
    parser.add_argument(
        "--embedder",
        choices=["sentence-transformers", "hashing"],
        default="sentence-transformers",
    )
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--collection", default=None)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        return _inspect(args.path)

    embedder = create_embedder(args.embedder, args.model, args.device)
    collection = args.collection or _collection_name(embedder.name)
    config = KnowledgeConfig(
        embedding_model=embedder.name,
        embedding_device=args.device,
        collection_name=collection,
        database_path=args.db,
    )
    store = ChromaVectorStore(args.db, collection, embedder.dimensions)
    pipeline = KnowledgePipeline(config, embedder, store, progress=print)

    if args.command == "index":
        report = pipeline.index(args.paths, force=args.force)
        print(json.dumps(_as_json(report), indent=2))
        return 0 if report.failed == 0 else 2

    results = pipeline.search(args.query, limit=args.limit)
    print(json.dumps([_as_json(result) for result in results], indent=2, ensure_ascii=False))
    return 0


def _inspect(path: Path) -> int:
    sections = ParserRegistry().parse(path.expanduser().resolve())
    for section in sections:
        print(f"\n--- {section.location} ---\n{section.text}")
    print(f"\nExtracted {len(sections)} section(s).")
    return 0


def _collection_name(model_name: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in model_name)
    return f"documents_{cleaned.lower()}"[:63]


def _as_json(value: Any) -> Any:
    fields = getattr(value, "__dataclass_fields__", None)
    if fields:
        return {name: _as_json(getattr(value, name)) for name in fields}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _as_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_json(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())

