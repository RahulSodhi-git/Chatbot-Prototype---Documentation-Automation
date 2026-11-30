# Agentic RAG upgrade

Opt-in read-only LangGraph pipeline for the existing documentation assistant.
Specialist LLM nodes plan queries, grade evidence, generate answers and verify
grounding; a retrieval node queries the existing persistent ChromaDB collection.
One query rewrite is permitted. Unsupported answers abstain. No browser actions
are automatically executed by the graph.

## Setup
Use Python 3.11 in a fresh virtual environment.
```sh
pip install -r requirements-agentic.txt
python -m pytest tests/test_graph_pipeline.py
```
Configure environment variables (never commit credentials):
- RAG_PROVIDER=bedrock (default), BEDROCK_MODEL_ID, AWS_REGION
- Or RAG_PROVIDER=openai, OPENAI_API_KEY, optionally RAG_MODEL
- AGENTIC_RAG_ENABLED=1 enables the new path for chat requests.

Bedrock requires an accessible model supporting structured output/tool calling,
AWS credentials via the standard SDK chain, and appropriate IAM permissions.
Existing ChromaDB uses all-MiniLM-L6-v2 embeddings (384 dimensions), cosine
distance and workflow-aware three-step chunks. Ingest existing manifests with
rag.rag_engine.ingest_manifest before querying. No embedding migration is needed.

Run server.py as before. With the flag enabled, /api/chat uses the graph and
returns answer, verified, sources, engine and retrieval_attempts. Disable the
flag to restore legacy guide routing and PDF/video links. Existing explicit
documentation generation endpoints remain unchanged.

## Limits
LLM verification is probabilistic, not a security boundary. The graph is
request-scoped; no durable checkpointing or autonomous browser execution is
enabled. Use authenticated access, document ACLs, isolated session memory,
redaction and monitoring before enterprise deployment. The existing local app
is not a hardened multi-tenant service. Test with representative questions and
measure retrieval recall, grounding, latency and cost before rollout.
