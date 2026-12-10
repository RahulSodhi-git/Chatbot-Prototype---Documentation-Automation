"""Simple one-file RAG chatbot backend.

Learning flow:
    PDF folder -> text -> chunks -> embeddings -> ChromaDB -> LangGraph -> LLM

Start at the SETTINGS section below. In normal use, the only line a beginner
needs to change is DOCUMENTS_FOLDER.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict


# =============================================================================
# 1. SETTINGS - CHANGE THESE VALUES FIRST
# =============================================================================

# This is the Desktop folder currently containing your 22 PDFs.
# Change only this line when you want to use another document folder.
DOCUMENTS_FOLDER = Path.home() / "OneDrive" / "Desktop" / "docs for chatbot"

# ChromaDB saves the generated vectors here. Do not put original documents here.
DATABASE_FOLDER = Path(__file__).parent / "data" / "chroma"
COLLECTION_NAME = "chatbot_documents"

# "simple" works offline and downloads nothing.
# "huggingface" gives better semantic search but needs a downloaded model.
EMBEDDING_TYPE = "simple"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384

# A chunk is a small section of document text.
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50

# The chatbot starts without an LLM so the RAG pipeline is free and testable.
# Other choices: ollama, openrouter, gemini, llama_cpp, huggingface.
DEFAULT_LLM_PROVIDER = "retrieval"
DEFAULT_LLM_MODEL = "no-llm"

# The complete D drive is blocked. This includes every folder inside D:.
EXCLUDED_DRIVES = {"D:"}


# =============================================================================
# 2. SMALL DATA OBJECTS
# =============================================================================

@dataclass
class SearchResult:
    text: str
    source: str
    page: int
    score: float


class ChatState(TypedDict, total=False):
    """Information passed from one LangGraph step to the next."""

    question: str
    provider: str
    model_name: str
    use_agent: bool
    context: str
    sources: list[dict[str, Any]]
    answer: str
    history: list[str]


# =============================================================================
# 3. DOCUMENT SAFETY AND LOADING
# =============================================================================

def check_allowed_folder(folder: Path) -> Path:
    """Resolve a folder and refuse D: or an entire drive root."""
    folder = folder.expanduser().resolve()
    drive = folder.drive.upper()

    if drive in EXCLUDED_DRIVES:
        raise PermissionError(f"Drive {drive} is blocked from this chatbot")

    if drive and folder == Path(folder.anchor):
        raise PermissionError("Choose a folder, not a complete drive")

    if not folder.exists():
        raise FileNotFoundError(
            f"Document folder does not exist: {folder}\n"
            "Create it, add your PDFs, or change DOCUMENTS_FOLDER at the top of chatbot.py."
        )

    if not folder.is_dir():
        raise ValueError(f"This is not a folder: {folder}")

    return folder


def find_documents(folder: Path) -> list[Path]:
    """Find PDF and text files inside the selected folder and its subfolders."""
    folder = check_allowed_folder(folder)
    files = []

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}:
            files.append(path)

    return sorted(files)


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Return PDF text as a list of (page number, text)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install PDF support with: pip install pypdf") from exc

    pages = []
    reader = PdfReader(str(path))

    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append((page_number, text))

    return pages


def read_document(path: Path) -> list[tuple[int, str]]:
    """Read one supported document."""
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)

    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [(1, text)] if text else []


def clean_text(text: str) -> str:
    """Remove repeated spaces while keeping the words readable."""
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip()


def split_into_chunks(text: str) -> list[str]:
    """Split text into overlapping word groups."""
    words = text.split()
    if not words:
        return []

    step = CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS
    if step <= 0:
        raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_SIZE_WORDS")

    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start : start + CHUNK_SIZE_WORDS]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + CHUNK_SIZE_WORDS >= len(words):
            break

    return chunks


# =============================================================================
# 4. EMBEDDINGS
# =============================================================================

class SimpleEmbeddings:
    """Offline embeddings for learning and basic keyword similarity."""

    def __init__(self, vector_size: int = VECTOR_SIZE):
        self.vector_size = vector_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.vector_size
        words = re.findall(r"[a-z0-9]+", text.lower())

        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            position = int.from_bytes(digest[:4], "big") % self.vector_size
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[position] += sign

        length = math.sqrt(sum(number * number for number in vector))
        return [number / length for number in vector] if length else vector


def get_embeddings() -> Any:
    """Create the selected embedding model."""
    if EMBEDDING_TYPE == "simple":
        return SimpleEmbeddings()

    if EMBEDDING_TYPE == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise RuntimeError(
                "Install with: pip install langchain-huggingface sentence-transformers"
            ) from exc

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError("EMBEDDING_TYPE must be 'simple' or 'huggingface'")


# =============================================================================
# 5. CHROMADB VECTOR DATABASE
# =============================================================================

def get_database() -> Any:
    """Open the persistent ChromaDB vector database."""
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError(
            "Install with: pip install langchain-chroma chromadb"
        ) from exc

    DATABASE_FOLDER.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_FOLDER),
        embedding_function=get_embeddings(),
    )


def make_chunk_id(path: Path, page: int, chunk_number: int, text: str) -> str:
    """Create the same ID when the same document chunk is indexed again."""
    value = f"{path.resolve()}|{page}|{chunk_number}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def index_documents(folder: Path = DOCUMENTS_FOLDER) -> dict[str, int]:
    """Read documents, make chunks, embed them, and save them in ChromaDB."""
    try:
        from langchain_core.documents import Document
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

    files = find_documents(folder)
    if not files:
        raise FileNotFoundError(f"No PDF, TXT, or MD files found in {folder.resolve()}")

    database = get_database()
    documents = []
    document_ids = []
    successful_sources = []
    failed_files = 0

    for path in files:
        try:
            chunks_before_this_file = len(documents)
            for page_number, page_text in read_document(path):
                for chunk_number, chunk in enumerate(split_into_chunks(page_text), start=1):
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "source": str(path.resolve()),
                                "filename": path.name,
                                "page": page_number,
                                "chunk": chunk_number,
                            },
                        )
                    )
                    document_ids.append(
                        make_chunk_id(path, page_number, chunk_number, chunk)
                    )
            if len(documents) == chunks_before_this_file:
                failed_files += 1
                print(f"Skipped {path.name}: no readable text")
            else:
                successful_sources.append(str(path.resolve()))
                print(f"Loaded: {path.name}")
        except Exception as exc:
            failed_files += 1
            print(f"Skipped {path.name}: {exc}")

    if not documents:
        raise RuntimeError("The files were found, but no readable text was extracted")

    # Replace old chunks from these files. This prevents duplicates when a PDF
    # is edited and indexed again.
    for source in successful_sources:
        database.delete(where={"source": source})

    database.add_documents(documents, ids=document_ids)

    report = {
        "files_found": len(files),
        "files_failed": failed_files,
        "chunks_saved": len(documents),
    }
    print(json.dumps(report, indent=2))
    return report


def search_documents(question: str, limit: int = 5) -> list[SearchResult]:
    """Find document chunks that are closest to the question."""
    matches = get_database().similarity_search_with_score(question, k=limit)
    results = []

    for document, distance in matches:
        # Chroma returns distance: smaller means more similar. Convert it to a
        # friendly 0-to-1 score where a larger number means a better match.
        score = 1.0 / (1.0 + max(float(distance), 0.0))
        results.append(
            SearchResult(
                text=document.page_content,
                source=document.metadata.get("source", "Unknown file"),
                page=int(document.metadata.get("page", 0)),
                score=float(score),
            )
        )

    return results


# =============================================================================
# 6. MULTI-LLM SELECTION
# =============================================================================

def get_llm(provider: str, model_name: str) -> Any:
    """Create one LLM. The rest of the chatbot stays the same."""
    provider = provider.lower()

    if provider == "retrieval":
        return None

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError("Install with: pip install langchain-ollama") from exc
        return ChatOllama(model=model_name, temperature=0.1)

    if provider == "openrouter":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("Install with: pip install langchain-openai") from exc
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set the OPENROUTER_API_KEY environment variable")
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.1,
        )

    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError("Install with: pip install langchain-google-genai") from exc
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("Set the GOOGLE_API_KEY environment variable")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0.1)

    if provider == "llama_cpp":
        try:
            from langchain_community.chat_models import ChatLlamaCpp
        except ImportError as exc:
            raise RuntimeError(
                "Install with: pip install langchain-community llama-cpp-python"
            ) from exc
        model_path = Path(model_name).expanduser().resolve()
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
        try:
            from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install with: pip install langchain-huggingface transformers torch"
            ) from exc
        local_model = Path(model_name).expanduser().resolve()
        if not local_model.exists():
            raise FileNotFoundError(f"Local Hugging Face model not found: {local_model}")
        pipeline = HuggingFacePipeline.from_model_id(
            model_id=str(local_model),
            task="text-generation",
            model_kwargs={"local_files_only": True},
            pipeline_kwargs={"max_new_tokens": 1024},
        )
        return ChatHuggingFace(llm=pipeline)

    raise ValueError(f"Unknown LLM provider: {provider}")


def print_models() -> None:
    """Show supported providers and simple examples."""
    models = [
        ["retrieval", "no-llm", "Free, offline, shows matching document text"],
        ["ollama", "qwen3.5:2b", "Free local model through Ollama"],
        ["ollama", "gemma3:4b", "Free local model through Ollama"],
        ["llama_cpp", r"C:\models\model.gguf", "Free local GGUF model"],
        ["huggingface", r"C:\models\local-model", "Free local Transformers model"],
        ["openrouter", "openrouter/free", "Hosted free-router; API key required"],
        ["gemini", "your-gemini-model", "Hosted model; API key required"],
    ]
    print(json.dumps(models, indent=2))


# =============================================================================
# 7. LANGCHAIN RAG AND AI AGENT
# =============================================================================

def format_search_results(results: list[SearchResult]) -> tuple[str, list[dict[str, Any]]]:
    """Prepare retrieved text and simple source information."""
    context_parts = []
    sources = []

    for number, result in enumerate(results, start=1):
        context_parts.append(
            f"[{number}] File: {result.source}, page {result.page}\n{result.text}"
        )
        sources.append(
            {
                "number": number,
                "file": result.source,
                "page": result.page,
                "score": result.score,
            }
        )

    return "\n\n".join(context_parts), sources


def make_agent_tools() -> list[Any]:
    """Give an AI agent permission to search the document database."""
    try:
        from langchain_core.tools import tool
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

    @tool
    def search_knowledge_base(question: str) -> str:
        """Search the user's indexed PDFs for information relevant to a question."""
        results = search_documents(question, limit=5)
        context, _ = format_search_results(results)
        return context or "No matching document text was found."

    return [search_knowledge_base]


def run_agent(question: str, llm: Any) -> str:
    """Run a small LangChain tool-using agent."""
    if llm is None:
        raise RuntimeError("Agent mode needs an LLM; retrieval-only mode has no LLM")

    try:
        from langchain.agents import create_agent
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

    agent = create_agent(
        model=llm,
        tools=make_agent_tools(),
        system_prompt=(
            "You are a document assistant. Search the knowledge base before answering. "
            "Say when the documents do not contain the answer."
        ),
    )
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return str(result["messages"][-1].content)


# =============================================================================
# 8. LANGGRAPH WORKFLOW
# =============================================================================

def build_chat_graph(provider: str, model_name: str) -> Any:
    """Build a readable workflow: retrieve -> answer, or agent -> answer."""
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError("Install LangChain and LangGraph") from exc

    llm = get_llm(provider, model_name)

    def choose_path(state: ChatState) -> str:
        return "agent" if state.get("use_agent", False) else "retrieve"

    def retrieve(state: ChatState) -> dict[str, Any]:
        results = search_documents(state["question"], limit=5)
        context, sources = format_search_results(results)
        return {"context": context, "sources": sources}

    def answer(state: ChatState) -> dict[str, Any]:
        question = state["question"]
        context = state.get("context", "")
        history = state.get("history", [])

        if not context:
            answer_text = "I could not find matching information in the indexed documents."
        elif llm is None:
            answer_text = "Retrieval-only mode found these sections:\n\n" + context
        else:
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer only from the supplied document context. "
                        "If the answer is missing, say so. Cite sources as [1], [2], etc.",
                    ),
                    (
                        "human",
                        "Recent conversation:\n{history}\n\n"
                        "Question:\n{question}\n\nDocument context:\n{context}",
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

        new_history = history + [f"User: {question}", f"Assistant: {answer_text}"]
        return {"answer": answer_text, "history": new_history[-12:]}

    def agent_step(state: ChatState) -> dict[str, Any]:
        answer_text = run_agent(state["question"], llm)
        history = state.get("history", [])
        new_history = history + [
            f"User: {state['question']}",
            f"Assistant: {answer_text}",
        ]
        return {"answer": answer_text, "history": new_history[-12:], "sources": []}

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
    """Ask one question using the saved ChromaDB knowledge base."""
    graph_key = (provider, model_name)
    if graph_key not in GRAPHS:
        GRAPHS[graph_key] = build_chat_graph(provider, model_name)

    result = GRAPHS[graph_key].invoke(
        {
            "question": question,
            "provider": provider,
            "model_name": model_name,
            "use_agent": use_agent,
        },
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
# 9. FASTAPI REST/JSON BACKEND
# =============================================================================

def create_app() -> Any:
    """Create the local REST API used later by a web interface."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("Install FastAPI, Pydantic, and Uvicorn") from exc

    class IndexRequest(BaseModel):
        folder: str = str(DOCUMENTS_FOLDER)

    class SearchRequest(BaseModel):
        question: str = Field(min_length=1)
        limit: int = Field(default=5, ge=1, le=20)

    class ChatRequest(BaseModel):
        question: str = Field(min_length=1)
        provider: str = DEFAULT_LLM_PROVIDER
        model: str = DEFAULT_LLM_MODEL
        thread_id: str = "default"
        use_agent: bool = False

    app = FastAPI(
        title="Simple Document RAG Chatbot",
        version="1.0.0",
        description="One-file LangChain + LangGraph + ChromaDB chatbot backend",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        database = get_database()
        return {
            "status": "ok",
            "document_folder": str(DOCUMENTS_FOLDER),
            "stored_chunks": len(database.get().get("ids", [])),
            "D_drive_blocked": True,
        }

    @app.post("/index")
    def api_index(request: IndexRequest) -> dict[str, int]:
        try:
            return index_documents(Path(request.folder))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/search")
    def api_search(request: SearchRequest) -> list[dict[str, Any]]:
        results = search_documents(request.question, request.limit)
        return [result.__dict__ for result in results]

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
# 10. SIMPLE TERMINAL COMMANDS
# =============================================================================

def build_commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple one-file PDF RAG chatbot",
        epilog=(
            "Start with: python chatbot.py index\n"
            "Then ask:  python chatbot.py ask \"What do the PDFs say?\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Index the configured Desktop folder")
    index.add_argument("--folder", type=Path, default=DOCUMENTS_FOLDER)

    search = commands.add_parser("search", help="Search ChromaDB without an LLM")
    search.add_argument("question")
    search.add_argument("--limit", type=int, default=5)

    ask = commands.add_parser("ask", help="Ask the LangGraph RAG chatbot")
    ask.add_argument("question")
    ask.add_argument("--provider", default=DEFAULT_LLM_PROVIDER)
    ask.add_argument("--model", default=DEFAULT_LLM_MODEL)
    ask.add_argument("--thread", default="terminal")
    ask.add_argument("--agent", action="store_true")

    commands.add_parser("models", help="Show the supported model providers")
    commands.add_parser("serve", help="Start the FastAPI server")
    return parser


def main() -> int:
    args = build_commands().parse_args()

    try:
        if args.command == "index":
            index_documents(args.folder)

        elif args.command == "search":
            results = search_documents(args.question, args.limit)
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
            print_models()

        elif args.command == "serve":
            try:
                import uvicorn
            except ImportError as exc:
                raise RuntimeError("Install the API server with: pip install uvicorn") from exc
            uvicorn.run(create_app(), host="127.0.0.1", port=8000)

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
