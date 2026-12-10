# Local-First Multi-Model Agentic RAG Chatbot

The complete learning backend is in one file: **chatbot.py**.

It contains two levels:

1. A dependency-free offline document/vector demonstration using SQLite.
2. The complete AI-engineering backend using LangChain, LangGraph, ChromaDB, embeddings,
   multiple LLM providers, agent tools, memory, citations, FastAPI, REST, and JSON.

## Safety decision

The complete `D:` drive is excluded. The code refuses every path on `D:` and also refuses any
entire drive root. Only specifically selected folders on allowed drives can be indexed.

## Architecture

    selected documents
          ↓
    parsing and cleaning
          ↓
    overlapping chunks
          ↓
    embedding model
          ↓
    ChromaDB vector database
          ↓
    LangChain retriever and RAG prompt
          ↓
    LangGraph routing and memory
          ↓
    AI agent and tools
          ↓
    selected local or hosted LLM
          ↓
    answer with file citations

## Included technology

- Document loaders for text, code, CSV, JSON, HTML, notebooks, PDF, Word, Excel, PowerPoint,
  and optional image OCR
- Transparent word chunking with overlap
- Fully offline hashing embeddings for learning
- Local Hugging Face/Sentence Transformers embeddings for real semantic retrieval
- ChromaDB persistent vector database
- LangChain Documents, embeddings, vector store, retriever, prompt, chain, tools, and agents
- LangGraph StateGraph, conditional routing, state, checkpoint memory, and graph visualization
- RAG retrieval, MMR retriever support, source scores, and deterministic citations
- Multi-LLM gateway: retrieval-only, Ollama, llama.cpp, local Hugging Face, Gemini, OpenRouter
- Agent tools: document search, safe calculator, knowledge-base status, and local time
- FastAPI endpoints with JSON request and response models

## Step 1: run the dependency-free offline test

    python chatbot.py self-test

This proves scanning, chunking, 384-number vectors, SQLite storage, retrieval, unchanged-file
detection, and D-drive blocking without installing packages.

## Step 2: create the AI environment

Use Python 3.10 or newer. This project was tested locally with Python 3.10:

    py -3.10 -m venv .venv
    .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Copy `.env.example` to `.env` only when provider keys are needed. Never commit `.env`.

## Step 3: index an explicitly selected folder in ChromaDB

    python chatbot.py chroma-index "C:\Users\rsodh\Documents\ChatbotKnowledge"

The initial hashing embedding works locally. After downloading BGE Small to a local folder, use:

    python chatbot.py chroma-index "C:\Users\rsodh\Documents\ChatbotKnowledge" ^
      --embedding-provider huggingface ^
      --embedding-model "C:\models\bge-small-en-v1.5" ^
      --collection bge_documents

Use a different Chroma collection whenever the embedding model changes.

## Step 4: search without an LLM

    python chatbot.py chroma-search "What is the annual leave policy?"

## Step 5: run LangGraph in retrieval-only mode

    python chatbot.py chat "Summarize the leave policy"

This executes the graph and RAG path without needing an LLM.

## Step 6: choose an LLM

List configured choices:

    python chatbot.py models

Local Ollama example:

    python chatbot.py chat "Explain the policy" ^
      --provider ollama --llm-model qwen3.5:2b

Local llama.cpp example:

    python chatbot.py chat "Explain the policy" ^
      --provider llama_cpp --llm-model "C:\models\model.gguf"

OpenRouter free-router example after configuring `OPENROUTER_API_KEY`:

    python chatbot.py chat "Explain the policy" ^
      --provider openrouter --llm-model openrouter/free --agent

The model provider can change without changing document ingestion, embeddings, ChromaDB, or RAG.

## Step 7: start the REST/JSON API

    python chatbot.py serve

Open the interactive API documentation at:

    http://127.0.0.1:8000/docs

Endpoints:

- `GET /health`
- `GET /models`
- `POST /documents/index`
- `POST /search`
- `POST /chat`
- `GET /graph`

Example chat JSON:

    {
      "message": "What does the policy say?",
      "provider": "retrieval",
      "model": "no-llm",
      "thread_id": "learning-chat",
      "use_rag": true,
      "use_agent": false
    }

## What is deliberately not included yet

- A browser interface
- ngrok/public access
- Cloud deployment
- Automatic scanning of a full laptop or drive
- File modification or deletion tools

Those belong to later project stages. This stage remains local and read-only.

