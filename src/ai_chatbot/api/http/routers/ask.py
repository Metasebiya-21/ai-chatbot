"""POST /ask: one question in, the answer plus the evidence and trace that explain it."""

from __future__ import annotations

import time
from typing import Any

import openai
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ai_chatbot.rag.models import RAGState
from ai_chatbot.rag.pipeline import Orchestrator

router = APIRouter()


class AskRequest(BaseModel):
    # Bounded: the question goes into every LLM prompt and every retrieval.
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    title: str
    relevance: float
    sentences: list[str]


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    strategy: str | None
    groundedness: float | None  # NLI entailment of the answer; None if no verifier ran
    sources: list[Source]
    llm_calls: int
    latency_ms: float
    trace: list[dict[str, Any]]  # every step with its timing: why the answer is what it is


def get_orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


def to_response(state: RAGState, latency_ms: float) -> AskResponse:
    """Flatten the RAG state into JSON; sources are deduplicated across branches."""
    sources: dict[str, Source] = {}
    for branch in state.branches:
        for g in branch.docs:
            if g.doc.title not in sources or g.relevance > sources[g.doc.title].relevance:
                sources[g.doc.title] = Source(title=g.doc.title, relevance=round(g.relevance, 4),
                                              sentences=list(g.kept_sentences))
    return AskResponse(
        question=state.question,
        answer=state.answer or "",
        abstained=state.abstained,
        strategy=state.plan.strategy.value if state.plan else None,
        groundedness=state.verify.groundedness if state.verify else None,
        sources=sorted(sources.values(), key=lambda s: s.relevance, reverse=True),
        llm_calls=state.llm_calls,
        latency_ms=round(latency_ms, 1),
        trace=[{"step": e.step, "ms": round(e.ms, 1), **e.detail} for e in state.trace],
    )


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, orchestrator: Orchestrator = Depends(get_orchestrator)) -> AskResponse:
    # Sync on purpose: FastAPI runs it in a worker thread, so a 20 s question never blocks the loop.
    start = time.perf_counter()
    try:
        state = orchestrator.run(body.question.strip())
    except openai.APIConnectionError as e:
        raise HTTPException(503, "LLM endpoint unreachable; is Ollama running?") from e
    return to_response(state, (time.perf_counter() - start) * 1000)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
