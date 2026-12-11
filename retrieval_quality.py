"""Structured retrieval plans, local reranking, and evidence checks."""

import json
import logging
import os
import re
import time
from functools import lru_cache
from threading import Lock
from typing import Literal

from pydantic import BaseModel, Field


LOGGER = logging.getLogger("chatbot")
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_LOCK = Lock()
Kind = Literal["any", "figure", "table", "equation"]


class SearchQuery(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    kind: Kind = "any"


class SearchPlan(BaseModel):
    queries: list[SearchQuery] = Field(min_length=1, max_length=3)


class EvidenceVerdict(BaseModel):
    sufficient: bool
    missing: str = Field(default="", max_length=300)


class EvidenceCitation(BaseModel):
    source: int = Field(ge=1)
    quote: str = Field(min_length=5, max_length=900)


class Claim(BaseModel):
    text: str = Field(min_length=1, max_length=900)
    citations: list[EvidenceCitation] = Field(min_length=1, max_length=4)


class GroundedAnswer(BaseModel):
    claims: list[Claim] = Field(min_length=1, max_length=8)


class AnswerVerdict(BaseModel):
    supported: bool
    issue: str = Field(default="", max_length=300)


def plan_question(question: str, previous_question: str = "") -> SearchPlan:
    """Use deterministic routing for local search and as the planner fallback."""
    parts = [part.strip() for part in re.split(r"\?\s+", question) if part.strip()]
    if len(parts) > 1:
        return SearchPlan(queries=[
            plan_question(part, previous_question).queries[0] for part in parts[:3]
        ])
    kind: Kind = "any"
    for pattern, content_type in (
        (r"\b(figures?|diagrams?|charts?|plots?)\b", "figure"),
        (r"\b(tables?)\b", "table"),
        (r"\b(equations?|formulas?|formulae)\b", "equation"),
    ):
        if re.search(pattern, question, re.I):
            kind = content_type
            break
    question = question.strip()
    if previous_question and re.search(r"\b(it|that|those|they|them|this)\b", question, re.I):
        question = f"{question} Previous topic: {previous_question}"[:4000]
    queries = [SearchQuery(text=question, kind=kind)]
    comparison = re.match(r"(?:compare|contrast)\s+(.+?)\s+(?:and|with|versus|vs\.?)\s+(.+)", question, re.I)
    if comparison:
        queries = [SearchQuery(text=part.strip(" ?."), kind=kind) for part in comparison.groups() if part.strip(" ?.")]
    return SearchPlan(queries=queries)


@lru_cache(maxsize=1)
def get_reranker():
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        RERANKER, max_length=512, device="cuda" if torch.cuda.is_available() else "cpu",
        activation_fn=torch.nn.Sigmoid(),
    )


def rerank(question: str, candidates: list, limit: int, passage_text=None) -> list:
    if not candidates:
        return []
    start = time.perf_counter()
    with RERANK_LOCK:
        scores = get_reranker().predict(
            [(question, passage_text(candidate) if passage_text else candidate.text)
             for candidate in candidates],
            batch_size=8, show_progress_bar=False,
        )
    for candidate, score in zip(candidates, scores):
        candidate.relevance = float(score)
    LOGGER.info("rerank candidates=%d elapsed_ms=%.0f", len(candidates), (time.perf_counter() - start) * 1000)
    return sorted(candidates, key=lambda candidate: candidate.relevance, reverse=True)[:limit]


def threshold(path, corpus: str) -> float | None:
    configured = os.getenv("CHATBOT_RELEVANCE_THRESHOLD")
    if configured is not None:
        value = float(configured)
    elif path.is_file():
        calibration = json.loads(path.read_text(encoding="utf-8"))
        if calibration.get("reranker") != RERANKER or calibration.get("collection") != corpus:
            return None
        value = calibration["threshold"]
    else:
        return None
    if not 0 <= value <= 1:
        raise ValueError("The relevance threshold must be between zero and one")
    return value


def validate_citations(answer: GroundedAnswer, evidence: list) -> bool:
    """Require every citation to identify a retrieved source and an exact quote."""
    for claim in answer.claims:
        if re.search(r"\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]", claim.text):
            return False
        for citation in claim.citations:
            if citation.source > len(evidence):
                return False
            quote = " ".join(citation.quote.split())
            text = " ".join(evidence[citation.source - 1].text.split())
            if not quote or quote not in text:
                return False
    return True
