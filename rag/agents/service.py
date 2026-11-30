def ask_graph(question, history=None):
    from rag.rag_engine import retrieve
    from .models import model
    from .workflow import build_graph
    result = build_graph(model(), lambda q: retrieve(q, n_results=4)).invoke(
        {"question": question, "history": history or []}, config={"recursion_limit": 20})
    return {"answer": result["answer"], "verified": result.get("verified", False),
            "sources": [result["hits"][i-1]["metadata"] for i in result.get("citations", [])],
            "engine": "langgraph", "retrieval_attempts": result["attempts"]}
