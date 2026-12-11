# Technical PDF chatbot

The chatbot indexes a local PDF folder and answers questions with page-level
evidence. The default PDF directory is `OneDrive/Desktop/docs for chatbot`
inside your home directory. Set `CHATBOT_PDF_FOLDER` to choose another folder.

## Install and index

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python chatbot.py index
```

BGE-large and the MiniLM cross-encoder use CUDA when a compatible PyTorch
build and GPU are available. They also run on CPU. The model weights are
downloaded on first use and cached locally.

For OCR, place Tesseract's `eng.traineddata` in `data/tessdata` or set
`CHATBOT_TESSDATA` to the directory containing it. OCR covers scanned pages and
image regions that lack an extractable text layer. Layout, cross-page continuity,
table detection, and equation detection use heuristics. For charts and diagrams
the system retains a rendered region, its caption, and available text. It can
return that screenshot as evidence. Answer generation uses the textual portion
of those sources.

Indexing fingerprints PDFs and copies unchanged vectors to a replacement
collection. Changed PDFs are processed again. Deleted PDFs disappear from the
replacement. The index pointer switches only after the new collection is
validated. The previous collections and image assets remain in the ignored
`data` directory. Back up or prune old collections deliberately if disk use
becomes a concern.

## Search and chat

```powershell
python chatbot.py search "How does robust auto-tuning work?"
python chatbot.py evaluate labeled-questions.json --calibrate
python chatbot.py ask "How does robust auto-tuning work?"
python chatbot.py ask "Compare PI and PID tuning" --provider ollama --model qwen3.5:2b --agent
```

Search returns ranked candidates even when they provide too little evidence to
answer. Provide a JSON array with a `question` and `split` per object. Use
`calibration` or `holdout` for the split. For answerable questions, add the gold
`file` name and optionally its 1-based `page`, `kind`, or exact `quote`. Omit
`file` for questions the corpus does not support. Both splits must contain
answerable and unanswerable cases. Calibration is local to the active collection.
Revalidate it after an index change or set an independently validated
`CHATBOT_RELEVANCE_THRESHOLD` between 0 and 1.

Queries are planned before retrieval. BGE and BM25 generate candidates and the
cross-encoder scores them against the question. BM25 and retrieval results are
cached per server process and index version. Chat can retry the search once if
the evidence is weak. Hosted or local generators return structured claims and
citations, which are checked against exact quotes and then evaluated for
support. A rejected answer has one revision attempt. Chat abstains if a gate
cannot be satisfied. Conversation checkpoints are stored locally in SQLite.

The base install supports retrieval-only mode. Install the provider package
listed in `requirements.txt` before using a generator. Configure an optional
fallback with `CHATBOT_FALLBACK_PROVIDER` and `CHATBOT_FALLBACK_MODEL`. A local
request can use a hosted fallback only if `CHATBOT_ALLOW_HOSTED_FALLBACK=1`.
Hosted generation sends the retrieved text to the selected provider.

## Local API

Set `CHATBOT_API_KEYS` to a JSON object mapping account names to distinct random
keys of at least 24 characters. Set `CHATBOT_API_ADMINS` to the comma-separated
account names allowed to rebuild the index. Use
`CHATBOT_API_MODELS` to allow specific provider/model combinations for API
clients. Retrieval-only mode is available to every authenticated account.

Run `python chatbot.py serve` and open `http://127.0.0.1:8000/docs`. The app
listens on the loopback interface. Supply your key as an
`Authorization: Bearer <key>` header.

- `GET /health` reports index readiness.
- `POST /index` rebuilds the index for an administrator.
- `POST /search` returns ranked passages and source metadata.
- `POST /chat` answers with validated sources or reports insufficient evidence.
- `GET /assets/{asset_id}` returns a figure or table image from the active index.

Give each independent conversation its own `thread_id`. Account credentials
isolate conversation history. The indexed PDF corpus is shared by authenticated
accounts. Set `CHATBOT_LOG_LEVEL` to control stage timings, token counts,
decisions, and errors in the logs.

Run the backend regression tests with `python -m unittest discover -s tests -v`.
