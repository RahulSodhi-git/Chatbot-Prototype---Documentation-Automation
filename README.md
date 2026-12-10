# Simple One-File Document Chatbot

All chatbot code is in **`chatbot.py`**.

The learning flow is:

    PDF folder
        ↓
    read PDF text with PyMuPDF
        ↓
    split text into chunks with the BGE-large tokenizer
        ↓
    create 1,024-number BGE-large embeddings
        ↓
    save vectors in ChromaDB
        ↓
    combine BGE semantic search with BM25 keyword search
        ↓
    control the steps with LangGraph
        ↓
    answer with the selected LLM

## Current document folder

The default PDF folder is `OneDrive/Desktop/docs for chatbot` inside your home
directory. Set the `CHATBOT_PDF_FOLDER` environment variable to use a different
folder. The chatbot searches that folder and its subfolders for PDFs.

## Install

    py -3.10 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

## 1. Index the documents

    python chatbot.py index

This performs the complete document pipeline and saves the vectors in ChromaDB.

The configured retrieval method is hybrid:

    BGE-large semantic search (1,024 dimensions, 70%)
                      +
    BM25 exact-keyword search (30%)
                      ↓
    Reciprocal Rank Fusion

`BAAI/bge-large-en-v1.5` uses CUDA when available and falls back to CPU. Its
tokenizer creates chunks of up to 300 content tokens with about 50 tokens of
overlap. Run the index command again to replace an older word-based index.

Searches reuse the saved Chroma vectors. A running server builds BM25 on its
first search and reuses it until you reindex through `POST /index`. Each
standalone CLI invocation starts a new process.

## 2. Search without an LLM

    python chatbot.py search "What do the documents say about safety?"

## 3. Ask the LangGraph chatbot

    python chatbot.py ask "Summarize the main subject of the documents"

The default `retrieval` mode is completely local and does not need an LLM.

Ollama example:

    python chatbot.py ask "Explain the documents simply" --provider ollama --model qwen3.5:2b

OpenRouter example:

    python chatbot.py ask "Explain the documents simply" --provider openrouter --model openrouter/free

Agent example:

    python chatbot.py ask "Find the important rules" --provider ollama --model qwen3.5:2b --agent

Show all model choices:

    python chatbot.py models

## 4. Start the REST API

    python chatbot.py serve

Open the API page:

    http://127.0.0.1:8000/docs

API endpoints:

- `GET /health`
- `POST /index`
- `POST /search`
- `POST /chat`

## Main settings

The settings at the beginning of `chatbot.py` control:

- Document folder
- ChromaDB folder
- Embedding model
- Vector size
- Token chunk size and overlap
- Default LLM provider and model

The implementation remains in one Python file so each stage can be read from top to bottom.
