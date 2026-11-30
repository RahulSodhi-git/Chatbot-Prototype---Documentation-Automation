# Architecture and navigation

## Two independent pipelines

Knowledge creation: run_pipeline.py → capture/playwright_agent.py →
generate/doc_generator.py → rag/rag_engine.py:ingest_manifest →
persistent ChromaDB. The manifest carries ordered screenshots and captions.
Existing intelligence modules support planning, selector recovery, verification
and experience memory.

Knowledge consumption: server.py:/api/chat → feature flag →
rag/graph_pipeline.py → rag/agents/service.py → workflow.py.
The service injects a model from models.py and the existing retrieve function.
State and structured outputs live in state.py. The graph performs planning,
retrieval, grading, one optional rewrite, generation and verification.
The legacy route is retained when the flag is disabled.

## Ownership rules

- API: request validation and response serialization; no new model logic.
- Models: provider configuration and client construction.
- State: typed contracts, no network calls.
- Workflow: agent decisions and graph edges; inject dependencies for tests.
- Service: connect the graph to actual retrieval and model adapters.
- Retrieval: existing chunking, embedding and vector storage.
- Capture and generation: explicit browser and document operations.
- Tests: mock model and retriever for deterministic graph checks.

## Reading order

1. README.md
2. rag/agents/state.py
3. rag/agents/workflow.py
4. rag/agents/models.py
5. rag/agents/service.py
6. rag/rag_engine.py
7. server.py
8. run_pipeline.py and intelligence modules

## Migration boundary

Existing modules and entry points stay in place to avoid breaking path-based
imports, recipe references and UI links. The new graph implementation is
physically separated into a package. Further relocation of legacy modules
requires a complete import inventory and end-to-end regression tests.
