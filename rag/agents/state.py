from typing import TypedDict
from pydantic import BaseModel, Field

class State(TypedDict, total=False):
    question: str
    query: str
    history: list[str]
    hits: list[dict]
    attempts: int
    relevant: bool
    answer: str
    citations: list[int]
    verified: bool

class SearchPlan(BaseModel):
    query: str

class Relevance(BaseModel):
    relevant: bool

class Draft(BaseModel):
    answer: str
    citations: list[int] = Field(default_factory=list)

class Verdict(BaseModel):
    supported: bool

