# Intelligent Document Knowledge System

Part 1 of the chatbot project: turn documents into searchable knowledge.

## What this part does

1. Scans approved folders without modifying source files.
2. Extracts text from common document formats.
3. Splits extracted text into overlapping chunks.
4. Converts each chunk into an embedding vector.
5. Stores vectors and source metadata in ChromaDB.
6. Converts a question with the same embedding model and returns the nearest chunks.

The embedding model does not store documents. It only creates vectors. ChromaDB stores the
vectors, chunk text, and source metadata.

## Supported sources

- Text, Markdown, code, CSV, JSON, YAML, XML, HTML, and Jupyter notebooks
- PDF through pypdf
- Word through python-docx
- Excel through openpyxl
- PowerPoint through python-pptx
- Images through the optional OCR dependencies and a local Tesseract installation

## Setup

Use Python 3.12. The computer currently has Python 3.14, which is intentionally excluded because
some AI packages may not support it yet.

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -e ".[dev]"

## Index documents

    knowledge index "D:\Documents" --db data/chroma

The default embedding model is `BAAI/bge-small-en-v1.5`. The first run downloads it.

For a fast demonstration that downloads no AI model, use the deterministic test embedder:

    knowledge index "D:\Documents" --embedder hashing --db data/chroma-demo

## Search

    knowledge search "What is the annual leave policy?" --db data/chroma

Search must use the same embedding model and vector collection used during indexing.

## Explain a file

    knowledge inspect "D:\Documents\policy.pdf"

## Run tests

    pytest

## Safety

- Scanning is read-only.
- System, cache, environment, secret, and executable files are excluded by default.
- Symlinks are not followed.
- File count and individual file size have configurable limits.
- Original files remain in their current locations.

## Project structure

    src/knowledge_base/
      scanner.py       safe file discovery
      parsers.py       file-to-text extraction
      chunker.py       overlapping text chunks
      embeddings.py    embedding-provider interface
      vectorstores.py  vector-store interface
      pipeline.py      indexing and retrieval orchestration
      cli.py           terminal commands

LangChain, LangGraph, the LLM answer generator, and the web interface belong to later project
parts. This package deliberately keeps Part 1 understandable and independently testable.

