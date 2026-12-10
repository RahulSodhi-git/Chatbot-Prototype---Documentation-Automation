# Offline Document Knowledge System — Part 1

The complete Part 1 learning code is intentionally contained in one file:

**offline_knowledge_base.py**

It performs the full flow:

    documents
        ↓
    extract text
        ↓
    split into chunks
        ↓
    convert chunks into vectors
        ↓
    store vectors and source information in SQLite
        ↓
    convert a question into a vector
        ↓
    return the closest document chunks

LangChain, LangGraph, an LLM, an API server, and an interface are intentionally not used yet.

## Run immediately—no installation required

The default learning mode uses only Python and works without internet:

    python offline_knowledge_base.py self-test

Index a folder:

    python offline_knowledge_base.py index "D:\Documents"

Search it:

    python offline_knowledge_base.py search "What is the annual leave policy?"

Check the local database:

    python offline_knowledge_base.py status

Read a file without indexing it:

    python offline_knowledge_base.py inspect "D:\Documents\policy.txt"

The local vector bank is saved at **data/offline_knowledge.sqlite3**.

## What offline embedding means here

The default hashing embedder creates a 384-number vector using local word features. It is
dependency-free and makes the complete process easy to study. It is not as intelligent as a
trained semantic embedding model.

After the basic flow is clear, download an embedding model once and keep it in a laptop folder.
Then run it without internet:

    pip install sentence-transformers
    python offline_knowledge_base.py index "D:\Documents" ^
      --embedder sentence-transformers ^
      --model "C:\models\bge-small-en-v1.5" ^
      --database data\bge_knowledge.sqlite3

The program uses local-files-only mode, so it will not silently download a model.

Good local embedding models to compare later:

- BAAI BGE Small English
- Multilingual E5 Small
- Nomic Embed Text
- all-MiniLM-L6-v2

Each embedding model should use a separate database file.

## Optional document packages

Plain text, Markdown, code, CSV, JSON, HTML, and notebooks work with the Python standard
library. Other formats require local parser packages:

    pip install -r requirements-optional.txt

Image OCR additionally requires Tesseract installed on Windows.

## Safety

- Source documents are read-only.
- Symlinks are not followed.
- Windows system, cache, environment, executable, and common secret files are excluded.
- Original documents remain in their current locations.
- Only extracted chunks, vectors, file paths, and metadata are stored locally.

## Learning order inside the file

1. Configuration and data objects
2. Safe file scanning
3. Document parsing
4. Chunking
5. Embedding models
6. SQLite vector bank
7. Indexing and retrieval
8. Command-line program

This is the offline foundation. LangChain and LangGraph will be added only after this flow works
with real laptop documents.

