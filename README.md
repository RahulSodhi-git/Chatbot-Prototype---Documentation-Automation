# Simple One-File Document Chatbot

All chatbot code is in **`chatbot.py`**.

The learning flow is:

    PDF folder
        ↓
    read PDF text
        ↓
    split text into chunks
        ↓
    create 384-number embeddings
        ↓
    save vectors in ChromaDB
        ↓
    retrieve matching chunks with LangChain
        ↓
    control the steps with LangGraph
        ↓
    answer with the selected LLM

## Current document folder

The code currently uses the Desktop folder containing the 22 PDFs:

    C:\Users\rsodh\OneDrive\Desktop\docs for chatbot

To use another folder, change only `DOCUMENTS_FOLDER` near the top of `chatbot.py`.

The complete `D:` drive is blocked. The chatbot cannot scan any folder on that drive.

## Install

    py -3.10 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

## 1. Index the documents

    python chatbot.py index

This performs the complete document pipeline and saves the vectors in ChromaDB.

To temporarily use a different folder without editing the code:

    python chatbot.py index --folder "C:\path\to\documents"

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
- Chunk size and overlap
- Default LLM provider and model
- Blocked drives

The implementation remains in one Python file so each stage can be read from top to bottom.
