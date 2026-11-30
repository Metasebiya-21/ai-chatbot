"""Planner adapters (Adaptive)."""

from __future__ import annotations

from ai_chatbot.rag.models import Plan, RAGState, Strategy


class TrivialPlanner:
    """Baseline: always one retrieval with the question as-is."""

    def plan(self, question: str, state: RAGState) -> Plan:
        return Plan(Strategy.SINGLE, (question,), "baseline: always SINGLE")
