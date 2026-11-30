"""Ports: what the orchestrator needs from each component, with no idea how it is done.

A Protocol is checked structurally: any class with matching methods fits, no inheritance.
So a test fake and a real model-backed adapter are interchangeable.

Ports that may call the LLM take `state`, and pass it on to the Generator, which charges
the call to the question's budget.
"""

from __future__ import annotations

from typing import Protocol

from ai_chatbot.rag.models import Doc, GradedDoc, Plan, RAGState, VerifyResult


class Planner(Protocol):
    """Adaptive: pick a strategy and sub-queries before any retrieval."""

    def plan(self, question: str, state: RAGState) -> Plan: ...


class Retriever(Protocol):
    """Return the top-k corpus paragraphs for a query, best first."""

    def retrieve(self, query: str, k: int) -> list[Doc]: ...


class Grader(Protocol):
    """Corrective A: grade each doc for the query and keep only its relevant sentences."""

    def grade(self, query: str, docs: list[Doc], state: RAGState) -> list[GradedDoc]: ...


class Generator(Protocol):
    """The only door to the LLM. Must call `state.charge_llm()` once per request."""

    def generate(self, system: str, user: str, state: RAGState) -> str: ...


class Verifier(Protocol):
    """Corrective B: is the answer grounded in the evidence, and does it answer everything?"""

    def verify(
        self, question: str, answer: str, evidence: list[GradedDoc], state: RAGState
    ) -> VerifyResult: ...
