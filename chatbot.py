"""One-file chatbot for the PDFs in one known Desktop folder.

Flow:
    PDFs -> text -> chunks -> embeddings -> ChromaDB -> LangGraph -> LLM

Run:
    python chatbot.py index
    python chatbot.py ask "What is Bayesian optimization?"
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, TypedDict

# Windows can cache Hugging Face models without symlinks. Hide that one-time warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pymupdf
import uvicorn
from fastapi import FastAPI, HTTPException
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

# These providers are optional. Keeping their imports here makes the file easy
# to inspect while allowing retrieval-only mode to work without every package.
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None

try:
    from langchain_community.chat_models import ChatLlamaCpp
except ImportError:
    ChatLlamaCpp = None

try:
    from langchain_huggingface import (
        ChatHuggingFace,
        HuggingFaceEmbeddings,
        HuggingFacePipeline,
    )
except ImportError:
    ChatHuggingFace = None
    HuggingFaceEmbeddings = None
    HuggingFacePipeline = None

# Some academic PDFs contain recoverable font or color-profile problems.
# PyMuPDF still extracts them; these two lines only hide noisy diagnostics.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


# =============================================================================
# 1. SIMPLE SETTINGS
# =============================================================================

# This is the only input location. The program reads PDFs only from this folder.
PDF_FOLDER = Path(
    os.environ.get(
        "CHATBOT_PDF_FOLDER", Path.home() / "OneDrive" / "Desktop" / "docs for chatbot"
    )
).expanduser()

PROJECT_FOLDER = Path(__file__).parent
CHROMA_FOLDER = PROJECT_FOLDER / "data" / "chroma"
CHROMA_COLLECTION = "chatbot_documents"

# Hybrid search combines semantic vectors with exact keyword matching.
EMBEDDING_TYPE = "hybrid"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
VECTOR_SIZE = 1024

# Dense search understands meaning. BM25 keyword search finds exact terms.
DENSE_SEARCH_WEIGHT = 0.7
KEYWORD_SEARCH_WEIGHT = 0.3
RRF_CONSTANT = 60

CHUNK_SIZE_TOKENS = 300
CHUNK_OVERLAP_TOKENS = 50

# The default mode searches the PDFs without requiring an LLM.
DEFAULT_LLM_PROVIDER = "retrieval"
DEFAULT_LLM_MODEL = "no-llm"

# These keep the large embedding model and database loaded between questions.
EMBEDDINGS: Any = None
DATABASE: Any = None
INDEX_LOCK = Lock()


# =============================================================================
# 2. PDF LOADING AND CHUNKING
# =============================================================================

@dataclass
class SearchResult:
    text: str
    file: str
    page: int
    score: float


def find_pdfs() -> list[Path]:
    """Return every PDF inside the configured folder and its subfolders."""
    if not PDF_FOLDER.exists():
        raise FileNotFoundError(f"PDF folder does not exist: {PDF_FOLDER}")

    pdfs = sorted(path for path in PDF_FOLDER.rglob("*.pdf") if path.is_file())
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in: {PDF_FOLDER}")

    return pdfs


def clean_text(text: str) -> str:
    """Make extracted PDF text easier to search and read."""
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Extract text from each readable page of one PDF."""
    pages = []
    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text", sort=True))
            if text:
                pages.append((page_number, text))

    return pages


@lru_cache(maxsize=1)
def get_chunk_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(EMBEDDING_MODEL, use_fast=True)


def split_text(text: str) -> list[str]:
    """Split original page text into overlapping embedding-token windows."""
    tokenizer = get_chunk_tokenizer()
    max_tokens = tokenizer.model_max_length - tokenizer.num_special_tokens_to_add()
    chunk_size = min(CHUNK_SIZE_TOKENS, max_tokens)
    if not 0 <= CHUNK_OVERLAP_TOKENS < chunk_size:
        raise ValueError("Token overlap must be nonnegative and smaller than chunk size")

    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    offsets = encoded.offset_mapping
    word_ids = encoded.word_ids()
    chunks = []
    start = 0
    while start < len(offsets):
        end = min(start + chunk_size, len(offsets))
        # Keep whole words where possible while measuring length in model tokens.
        while start + 1 < end < len(offsets) and word_ids[end - 1] == word_ids[end]:
            end -= 1
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == len(offsets):
            break
        next_start = max(start + 1, end - CHUNK_OVERLAP_TOKENS)
        while next_start > start + 1 and word_ids[next_start - 1] == word_ids[next_start]:
            next_start -= 1
        start = next_start

    return chunks


# =============================================================================
# 3. EMBEDDINGS
# =============================================================================

class SimpleEmbeddings:
    """Free offline embeddings for learning and basic document search."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * VECTOR_SIZE
        words = re.findall(r"[a-z0-9]+", text.lower())

        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            position = int.from_bytes(digest[:4], "big") % VECTOR_SIZE
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[position] += sign

        length = math.sqrt(sum(number * number for number in vector))
        return [number / length for number in vector] if length else vector


def get_embeddings() -> Any:
    """Create the selected embedding model."""
    global EMBEDDINGS

    if EMBEDDINGS is not None:
        return EMBEDDINGS

    if EMBEDDING_TYPE == "simple":
        EMBEDDINGS = SimpleEmbeddings()
        return EMBEDDINGS

    if EMBEDDING_TYPE in {"huggingface", "hybrid"}:
        if HuggingFaceEmbeddings is None:
            raise RuntimeError(
                "Install with: pip install langchain-huggingface sentence-transformers"
            )

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        EMBEDDINGS = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 8,
            },
            query_encode_kwargs={
                "prompt": "Represent this sentence for searching relevant passages: ",
                "normalize_embeddings": True,
            },
            show_progress=True,
        )
        return EMBEDDINGS

    raise ValueError("EMBEDDING_TYPE must be 'simple', 'huggingface', or 'hybrid'")


# =============================================================================
# 4. CHROMADB VECTOR DATABASE
# =============================================================================

def get_database() -> Any:
    """Open the ChromaDB collection used by this chatbot."""
    global DATABASE

    if DATABASE is not None:
        return DATABASE

    CHROMA_FOLDER.mkdir(parents=True, exist_ok=True)
    DATABASE = Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_FOLDER),
        embedding_function=get_embeddings(),
    )
    return DATABASE


def make_chunk_id(path: Path, page: int, chunk_number: int, text: str) -> str:
    value = f"{path}|{page}|{chunk_number}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def index_pdfs() -> dict[str, int]:
    """Replace the current collection with fresh vectors from the PDF folder."""
    global DATABASE

    pdfs = find_pdfs()
    get_chunk_tokenizer()
    documents = []
    document_ids = []
    failed = 0

    # Read everything before replacing the old collection. If PDF reading fails
    # completely, the existing database remains available.
    for pdf in pdfs:
        chunks_before = len(documents)
        try:
            for page_number, page_text in read_pdf(pdf):
                for chunk_number, chunk in enumerate(split_text(page_text), start=1):
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "file": str(pdf),
                                "filename": pdf.name,
                                "page": page_number,
                                "chunk": chunk_number,
                            },
                        )
                    )
                    document_ids.append(
                        make_chunk_id(pdf, page_number, chunk_number, chunk)
                    )

            if len(documents) == chunks_before:
                failed += 1
                print(f"Skipped: {pdf.name} (no readable text)")
            else:
                print(f"Loaded: {pdf.name}")
        except Exception as exc:
            failed += 1
            print(f"Skipped: {pdf.name} ({exc})")

    if not documents:
        raise RuntimeError("No readable PDF text was found")

    with INDEX_LOCK:
        get_keyword_index.cache_clear()
        database = get_database()
        database.delete_collection()
        DATABASE = None
        database = get_database()
        database.add_documents(documents, ids=document_ids)

    report = {
        "pdfs_found": len(pdfs),
        "pdfs_failed": failed,
        "chunks_saved": len(documents),
    }
    print(json.dumps(report, indent=2))
    return report


def keyword_tokens(text: str) -> list[str]:
    """Create lowercase words for BM25 keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def get_keyword_index(
    database: Any,
) -> tuple[list[str], list[dict[str, Any]], BM25Okapi | None]:
    """Build the keyword index once for the current collection in this process."""
    stored = database.get(include=["documents", "metadatas"])
    texts = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    corpus = [keyword_tokens(text) for text in texts]
    return texts, metadatas, BM25Okapi(corpus) if any(corpus) else None


def result_key(text: str, metadata: dict[str, Any]) -> str:
    """Identify the same chunk when dense and keyword search both find it."""
    return (
        f"{metadata.get('file')}|{metadata.get('page')}|"
        f"{metadata.get('chunk')}|{hashlib.sha1(text.encode()).hexdigest()}"
    )


def search_pdfs(question: str, limit: int = 5) -> list[SearchResult]:
    """Combine BGE semantic search and BM25 keyword search."""
    candidate_limit = max(limit * 4, 20)
    with INDEX_LOCK:
        database = get_database()
        texts, metadatas, bm25 = get_keyword_index(database)
        if not texts:
            return []

        # Use the same collection snapshot for dense results and the BM25 corpus.
        dense_matches = database.similarity_search_with_score(
            question,
            k=candidate_limit,
        )

    # 2. Sparse search: BM25 rewards exact words and technical terms.
    keyword_scores = bm25.get_scores(keyword_tokens(question)) if bm25 is not None else []
    keyword_order = sorted(
        (index for index, score in enumerate(keyword_scores) if score > 0),
        key=lambda index: keyword_scores[index],
        reverse=True,
    )[:candidate_limit]

    # 3. Fusion: combine both rankings. A result found by both rises higher.
    fused_scores: dict[str, float] = {}
    chunk_data: dict[str, tuple[str, dict[str, Any]]] = {}

    for rank, (document, _distance) in enumerate(dense_matches, start=1):
        key = result_key(document.page_content, document.metadata)
        fused_scores[key] = fused_scores.get(key, 0.0) + (
            DENSE_SEARCH_WEIGHT / (RRF_CONSTANT + rank)
        )
        chunk_data[key] = (document.page_content, document.metadata)

    for rank, index in enumerate(keyword_order, start=1):
        text = texts[index]
        metadata = metadatas[index]
        key = result_key(text, metadata)
        fused_scores[key] = fused_scores.get(key, 0.0) + (
            KEYWORD_SEARCH_WEIGHT / (RRF_CONSTANT + rank)
        )
        chunk_data[key] = (text, metadata)

    ranked_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:limit]
    best_score = fused_scores[ranked_keys[0]] if ranked_keys else 1.0

    results = []
    for key in ranked_keys:
        text, metadata = chunk_data[key]
        results.append(
            SearchResult(
                text=text,
                file=metadata.get("file", "Unknown PDF"),
                page=int(metadata.get("page", 0)),
                score=fused_scores[key] / best_score,
            )
        )

    return results


def format_results(results: list[SearchResult]) -> tuple[str, list[dict[str, Any]]]:
    """Prepare retrieved text for an LLM and sources for the user."""
    context = []
    sources = []

    for number, result in enumerate(results, start=1):
        context.append(f"[{number}] {result.file}, page {result.page}\n{result.text}")
        sources.append(
            {
                "number": number,
                "file": result.file,
                "page": result.page,
                "score": result.score,
            }
        )

    return "\n\n".join(context), sources


# =============================================================================
# 5. MULTIPLE LLM PROVIDERS
# =============================================================================

def get_llm(provider: str, model_name: str) -> Any:
    """Create the selected local or hosted language model."""
    provider = provider.lower()

    if provider == "retrieval":
        return None

    if provider == "ollama":
        if ChatOllama is None:
            raise RuntimeError("Install with: pip install langchain-ollama")
        return ChatOllama(model=model_name, temperature=0.1)

    if provider == "openrouter":
        if ChatOpenAI is None:
            raise RuntimeError("Install with: pip install langchain-openai")
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY first")
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.1,
        )

    if provider == "gemini":
        if ChatGoogleGenerativeAI is None:
            raise RuntimeError("Install with: pip install langchain-google-genai")
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("Set GOOGLE_API_KEY first")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0.1)

    if provider == "llama_cpp":
        if ChatLlamaCpp is None:
            raise RuntimeError(
                "Install with: pip install langchain-community llama-cpp-python"
            )
        model_path = Path(model_name).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {model_path}")
        return ChatLlamaCpp(
            model_path=str(model_path),
            n_ctx=4096,
            max_tokens=1024,
            temperature=0.1,
            verbose=False,
        )

    if provider == "huggingface":
        if ChatHuggingFace is None or HuggingFacePipeline is None:
            raise RuntimeError(
                "Install with: pip install langchain-huggingface transformers torch"
            )
        model_path = Path(model_name).resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Local model not found: {model_path}")
        pipeline = HuggingFacePipeline.from_model_id(
            model_id=str(model_path),
            task="text-generation",
            model_kwargs={"local_files_only": True},
            pipeline_kwargs={"max_new_tokens": 1024},
        )
        return ChatHuggingFace(llm=pipeline)

    raise ValueError(f"Unknown provider: {provider}")


def show_models() -> None:
    models = [
        ["retrieval", "no-llm", "Free and offline; returns matching PDF text"],
        ["ollama", "qwen3.5:2b", "Free local Ollama model"],
        ["ollama", "gemma3:4b", "Free local Ollama model"],
        ["llama_cpp", r"C:\models\model.gguf", "Free local GGUF model"],
        ["huggingface", r"C:\models\local-model", "Free local model"],
        ["openrouter", "openrouter/free", "Hosted; API key required"],
        ["gemini", "your-gemini-model", "Hosted; API key required"],
    ]
    print(json.dumps(models, indent=2))


# =============================================================================
# 6. LANGCHAIN AGENT
# =============================================================================

def make_agent_tools() -> list[Any]:
    @tool
    def search_pdf_knowledge(question: str) -> str:
        """Search the indexed PDF collection for information about a question."""
        context, _ = format_results(search_pdfs(question))
        return context or "No matching PDF information was found."

    return [search_pdf_knowledge]


def run_agent(question: str, llm: Any) -> str:
    if llm is None:
        raise RuntimeError("Agent mode needs an LLM")

    agent = create_agent(
        model=llm,
        tools=make_agent_tools(),
        system_prompt=(
            "You answer questions about the indexed PDFs. Search the PDF knowledge "
            "before answering and say when the answer is not present."
        ),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return str(result["messages"][-1].content)


# =============================================================================
# 7. LANGGRAPH CHAT WORKFLOW
# =============================================================================

class ChatState(TypedDict, total=False):
    question: str
    use_agent: bool
    context: str
    sources: list[dict[str, Any]]
    answer: str
    history: list[str]


def build_graph(provider: str, model_name: str) -> Any:
    llm = get_llm(provider, model_name)

    def choose_path(state: ChatState) -> str:
        return "agent" if state.get("use_agent") else "retrieve"

    def retrieve(state: ChatState) -> dict[str, Any]:
        context, sources = format_results(search_pdfs(state["question"]))
        return {"context": context, "sources": sources}

    def answer(state: ChatState) -> dict[str, Any]:
        question = state["question"]
        context = state.get("context", "")
        history = state.get("history", [])

        if not context:
            answer_text = "I could not find matching information in the PDFs."
        elif llm is None:
            answer_text = "Matching PDF sections:\n\n" + context
        else:
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer only from the PDF context. If the answer is absent, "
                        "say so. Cite sources using [1], [2], and so on.",
                    ),
                    (
                        "human",
                        "Recent conversation:\n{history}\n\nQuestion:\n{question}"
                        "\n\nPDF context:\n{context}",
                    ),
                ]
            )
            chain = prompt | llm | StrOutputParser()
            answer_text = chain.invoke(
                {
                    "history": "\n".join(history[-6:]),
                    "question": question,
                    "context": context,
                }
            )

        history = history + [f"User: {question}", f"Assistant: {answer_text}"]
        return {"answer": answer_text, "history": history[-12:]}

    def agent_step(state: ChatState) -> dict[str, Any]:
        answer_text = run_agent(state["question"], llm)
        history = state.get("history", [])
        history = history + [f"User: {state['question']}", f"Assistant: {answer_text}"]
        return {"answer": answer_text, "history": history[-12:], "sources": []}

    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("agent", agent_step)
    graph.add_conditional_edges(
        START,
        choose_path,
        {"retrieve": "retrieve", "agent": "agent"},
    )
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    graph.add_edge("agent", END)
    return graph.compile(checkpointer=InMemorySaver())


GRAPHS: dict[tuple[str, str], Any] = {}


def ask_chatbot(
    question: str,
    provider: str = DEFAULT_LLM_PROVIDER,
    model_name: str = DEFAULT_LLM_MODEL,
    thread_id: str = "default",
    use_agent: bool = False,
) -> dict[str, Any]:
    graph_key = (provider, model_name)
    if graph_key not in GRAPHS:
        GRAPHS[graph_key] = build_graph(provider, model_name)

    result = GRAPHS[graph_key].invoke(
        {"question": question, "use_agent": use_agent},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "provider": provider,
        "model": model_name,
        "thread_id": thread_id,
        "agent_used": use_agent,
    }


# =============================================================================
# 8. FASTAPI REST API
# =============================================================================

def create_app() -> Any:
    class SearchRequest(BaseModel):
        question: str = Field(min_length=1)
        limit: int = Field(default=5, ge=1, le=20)

    class ChatRequest(BaseModel):
        question: str = Field(min_length=1)
        provider: str = DEFAULT_LLM_PROVIDER
        model: str = DEFAULT_LLM_MODEL
        thread_id: str = "default"
        use_agent: bool = False

    app = FastAPI(title="PDF RAG Chatbot", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        pdf_count = len(find_pdfs())
        with INDEX_LOCK:
            stored_chunks = len(get_database().get(include=[]).get("ids", []))
        return {
            "status": "ok",
            "pdf_folder": str(PDF_FOLDER),
            "pdf_count": pdf_count,
            "stored_chunks": stored_chunks,
        }

    @app.post("/index")
    def api_index() -> dict[str, int]:
        try:
            return index_pdfs()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/search")
    def api_search(request: SearchRequest) -> list[dict[str, Any]]:
        return [result.__dict__ for result in search_pdfs(request.question, request.limit)]

    @app.post("/chat")
    def api_chat(request: ChatRequest) -> dict[str, Any]:
        try:
            return ask_chatbot(
                question=request.question,
                provider=request.provider,
                model_name=request.model,
                thread_id=request.thread_id,
                use_agent=request.use_agent,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


# =============================================================================
# 9. TERMINAL COMMANDS
# =============================================================================

def build_commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="One-file PDF RAG chatbot")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("index", help="Index the 22 PDFs")

    search = commands.add_parser("search", help="Search the PDFs without an LLM")
    search.add_argument("question")
    search.add_argument("--limit", type=int, default=5)

    ask = commands.add_parser("ask", help="Ask the LangGraph chatbot")
    ask.add_argument("question")
    ask.add_argument("--provider", default=DEFAULT_LLM_PROVIDER)
    ask.add_argument("--model", default=DEFAULT_LLM_MODEL)
    ask.add_argument("--thread", default="terminal")
    ask.add_argument("--agent", action="store_true")

    commands.add_parser("models", help="Show model choices")
    commands.add_parser("serve", help="Start the REST API")
    return parser


def main() -> int:
    args = build_commands().parse_args()

    try:
        if args.command == "index":
            index_pdfs()
        elif args.command == "search":
            results = search_pdfs(args.question, args.limit)
            print(json.dumps([result.__dict__ for result in results], indent=2))
        elif args.command == "ask":
            response = ask_chatbot(
                question=args.question,
                provider=args.provider,
                model_name=args.model,
                thread_id=args.thread,
                use_agent=args.agent,
            )
            print(json.dumps(response, indent=2))
        elif args.command == "models":
            show_models()
        elif args.command == "serve":
            uvicorn.run(create_app(), host="127.0.0.1", port=8000)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
