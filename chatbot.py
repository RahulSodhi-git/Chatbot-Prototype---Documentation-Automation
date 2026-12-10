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
from pathlib import Path
from typing import Any, TypedDict


# =============================================================================
# 1. SIMPLE SETTINGS
# =============================================================================

# This is the only input location. The program reads PDFs only from this folder.
PDF_FOLDER = Path(r"C:\Users\rsodh\OneDrive\Desktop\docs for chatbot")

PROJECT_FOLDER = Path(__file__).parent
CHROMA_FOLDER = PROJECT_FOLDER / "data" / "chroma"
CHROMA_COLLECTION = "chatbot_documents"

# "simple" works immediately and downloads nothing.
# Change to "huggingface" later for stronger semantic search.
EMBEDDING_TYPE = "simple"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_SIZE = 384

CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50

# The default mode searches the PDFs without requiring an LLM.
DEFAULT_LLM_PROVIDER = "retrieval"
DEFAULT_LLM_MODEL = "no-llm"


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


def split_text(text: str) -> list[str]:
    """Split long page text into overlapping groups of words."""
    words = text.split()
    step = CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS

    if step <= 0:
        raise ValueError("Chunk overlap must be smaller than chunk size")

    chunks = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + CHUNK_SIZE_WORDS]
        if chunk_words:
            chunks.append(" ".join(chunk_words))
        if start + CHUNK_SIZE_WORDS >= len(words):
            break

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
# 4. CHROMADB VECTOR DATABASE
# =============================================================================

def get_database() -> Any:
    """Open the ChromaDB collection used by this chatbot."""
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError("Install with: pip install langchain-chroma chromadb") from exc

    CHROMA_FOLDER.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_FOLDER),
        embedding_function=get_embeddings(),
    )


def make_chunk_id(path: Path, page: int, chunk_number: int, text: str) -> str:
    value = f"{path}|{page}|{chunk_number}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def index_pdfs() -> dict[str, int]:
    """Replace the current collection with fresh vectors from the PDF folder."""
    try:
        from langchain_core.documents import Document
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

    pdfs = find_pdfs()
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

    database = get_database()
    database.delete_collection()
    database = get_database()
    database.add_documents(documents, ids=document_ids)

    report = {
        "pdfs_found": len(pdfs),
        "pdfs_failed": failed,
        "chunks_saved": len(documents),
    }
    print(json.dumps(report, indent=2))
    return report


def search_pdfs(question: str, limit: int = 5) -> list[SearchResult]:
    """Return the PDF chunks most closely related to a question."""
    matches = get_database().similarity_search_with_score(question, k=limit)
    results = []

    for document, distance in matches:
        score = 1.0 / (1.0 + max(float(distance), 0.0))
        results.append(
            SearchResult(
                text=document.page_content,
                file=document.metadata.get("file", "Unknown PDF"),
                page=int(document.metadata.get("page", 0)),
                score=score,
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
            raise RuntimeError("Set OPENROUTER_API_KEY first")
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
            raise RuntimeError("Set GOOGLE_API_KEY first")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0.1)

    if provider == "llama_cpp":
        try:
            from langchain_community.chat_models import ChatLlamaCpp
        except ImportError as exc:
            raise RuntimeError(
                "Install with: pip install langchain-community llama-cpp-python"
            ) from exc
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
        try:
            from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install with: pip install langchain-huggingface transformers torch"
            ) from exc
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
    try:
        from langchain_core.tools import tool
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

    @tool
    def search_pdf_knowledge(question: str) -> str:
        """Search the indexed PDF collection for information about a question."""
        context, _ = format_results(search_pdfs(question))
        return context or "No matching PDF information was found."

    return [search_pdf_knowledge]


def run_agent(question: str, llm: Any) -> str:
    if llm is None:
        raise RuntimeError("Agent mode needs an LLM")

    try:
        from langchain.agents import create_agent
    except ImportError as exc:
        raise RuntimeError("Install LangChain with: pip install langchain") from exc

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
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError("Install LangChain and LangGraph") from exc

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
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("Install FastAPI, Pydantic, and Uvicorn") from exc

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
        return {
            "status": "ok",
            "pdf_folder": str(PDF_FOLDER),
            "pdf_count": len(find_pdfs()),
            "stored_chunks": len(get_database().get().get("ids", [])),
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
            try:
                import uvicorn
            except ImportError as exc:
                raise RuntimeError("Install Uvicorn with: pip install uvicorn") from exc
            uvicorn.run(create_app(), host="127.0.0.1", port=8000)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
