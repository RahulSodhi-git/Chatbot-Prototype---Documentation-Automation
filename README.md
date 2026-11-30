# Intelligent Document & Knowledge System

Agentic documentation automation and retrieval-augmented generation (RAG).

## Start here

| Goal | Entry point |
|---|---|
| Ask questions | `python server.py` |
| Generate documentation | `python run_pipeline.py` |
| Desktop interface | `python desktop.py` |
| Enable LangGraph and Bedrock | [Agentic RAG setup](AGENTIC_RAG.md) |
| Understand the code | [Architecture guide](docs/ARCHITECTURE.md) |

## Architecture

```mermaid
flowchart TD
  A[Web application] --> B[Playwright capture]
  B --> C[PDF and video generation]
  C --> D[Manifest chunking]
  D --> E[MiniLM embeddings]
  E --> F[(ChromaDB)]
  U[Chat UI] --> S[Flask API]
  S --> G[LangGraph planner]
  G --> R[Retrieve]
  F --> R
  R --> Q{Evidence sufficient?}
  Q -->|Yes| W[Generate answer]
  Q -->|Retry once| G
  Q -->|Exhausted| X[Abstain]
  W --> V{Verify grounding}
  V -->|Supported| Y[Answer and sources]
  V -->|Unsupported| X
```

## Repository map

```text
server.py                 Flask API and UI entry point
desktop.py                Desktop launcher
run_pipeline.py           Capture, generate, ingest entry point
config/                   Application settings
capture/                  Browser automation
generate/                 PDF and video generation
intelligence/             Existing planning, healing, memory, verification
rag/
  rag_engine.py           Chunking, embeddings, ChromaDB and legacy RAG
  smart_answer.py         Existing question-aware routing
  graph_pipeline.py       Stable compatibility entry point
  agents/
    state.py              Shared state and structured response schemas
    models.py             Bedrock and OpenAI LangChain adapters
    workflow.py           Specialist nodes and LangGraph routing
    service.py            Application-facing graph invocation
recipes/                  Workflow definitions
ui/                       Frontend templates and assets
tools/                    Development utilities
research/                 Existing design notes
tests/                    Automated tests
docs/                     Architecture documentation
requirements.txt          Existing dependencies
requirements-agentic.txt  Optional graph dependencies
AGENTIC_RAG.md            Agentic setup and limitations
```

## Quick start

Python 3.11 recommended. Use a virtual environment.

```bash
pip install -r requirements-agentic.txt
playwright install chromium
python -m pytest tests/test_graph_pipeline.py -v
python server.py
```

Open http://localhost:5000. The legacy chat remains the default.
For the new graph, configure the environment as described in
[AGENTIC_RAG.md](AGENTIC_RAG.md). Populate ChromaDB with generated manifests
before querying. Browser capture can change the target application; use an
authorized sandbox and explicit credentials.

## Scope and status

The graph is an opt-in prototype with specialist LLM nodes, not autonomous
browser execution. The existing capture and documentation pipeline remains
separate. Live provider integration and end-to-end testing are required before
production use. Never commit credentials or confidential documentation.

## Original project capabilities


An **agentic documentation-automation platform** that watches how a task is done in
a web application, turns it into a **step-by-step SOP with screenshots, a PDF, and a
video**, indexes everything into a **RAG knowledge base**, and answers colleagues'
questions through a chat assistant — with a self-improving agent loop that heals
itself when the target application's UI changes.

It runs on heuristics out of the box; add an LLM API key and the vision, planning,
and memory capabilities switch on.

---

## What it does

Three layers work together:

**1. Capture → Generate (the "doer")**
- A **Playwright** agent drives the target web app and records each step
  (`capture/`).
- A document generator turns the capture into a branded **PDF + video walkthrough**
  and per-question recipes (`generate/`, `recipes/`).

**2. Intelligence (the self-improving brain)** — `intelligence/`

```
 SEE ─► PLAN ─► CAPTURE ─► BUILD ─► VERIFY ─► REMEMBER ─► DISTILL ─┐
  ▲                ▲ (self-heal)              (diary)    (lessons) │
  └────────────────┴──── feedback + drift monitor ◄───────────────┘
```

| Stage | Role |
|-------|------|
| **SEE** (`resolver.py`) | Finds UI elements by *meaning* and ranks selector strategies by what worked before — self-healing selectors held in quarantine until proven. |
| **PLAN** (`autorecipe.py`) | Turns an official PDF/HTML into a step script + capture plan automatically. |
| **HEAL** | When selectors fail (UI drift), the model picks the intended control from the live page and clicks its real geometry — never onto destructive controls. |
| **VERIFY** (`verify.py`) | Self-checks every generated frame, scores it 0–100, and only lets grounded results teach the system. |
| **REMEMBER** (`memory.py`) | An experience diary of every build (success and failure) with reflections; agents retrieve similar past experiences before acting. |
| **DISTILL** (`distill.py`) | Compresses the diary into a compact `lessons.md` that every future run reads. |
| **LEARN / DRIFT / BRAIN** | Feedback reinforcement, screen-drift detection, and the single pluggable LLM entry point (`llm.py`). |

**3. Serve → Answer (the "teacher")**
- A **RAG engine** (`rag/`) indexes the generated docs (ChromaDB + sentence
  embeddings) for grounded, question-aware answers.
- A **Flask** server (`server.py`) exposes a chat API + an embeddable widget, and a
  **desktop app** (`desktop.py`) opens it as a native window for colleagues on the
  same network.

---

## Repository layout

```
capture/         # Playwright capture agent
generate/        # PDF + video + document generation
intelligence/    # self-improving agent loop (see table above)
rag/             # RAG engine, indexing, smart answers
recipes/         # per-question step scripts + capture plans
research/        # design notes and implementation write-ups
config/          # settings + example config (real config is git-ignored)
ui/              # chat widget templates/static
tools/           # evaluation, inspection and recipe-generation utilities
server.py        # Flask chat backend
desktop.py       # native desktop launcher
run_pipeline.py  # one command: capture → PDF/video → ingest into RAG
```

---

## Getting started

```bash
pip install -r requirements.txt
playwright install chromium

# End-to-end for one task: capture → generate → ingest
python run_pipeline.py                 # headed (watch the browser)
python run_pipeline.py --headless

# Serve the chat assistant
python server.py                       # → http://localhost:5000
python desktop.py                      # native desktop window
```

**Enabling the LLM layer:** add your API key to a local config (see
`config/intelligence.example.json`). Without a key the system falls back to
heuristics. Real config files, secrets, and generated `output/` are git-ignored —
keep credentials out of the repo.

---

## Tech stack

**Python** · **Playwright** · **Flask** · **ChromaDB + sentence-transformers**
(RAG) · **LLM-agnostic intelligence layer** · **PDF/video generation** ·
**pywebview** (desktop)
