"""The Orchestrator: the only place that decides what happens next."""

from __future__ import annotations

import re

from ai_chatbot.rag.models import BudgetExceeded, Branch, Grade, GradedDoc, RAGState, Strategy
from ai_chatbot.rag.ports import Generator, Grader, Planner, Retriever

IDK = "I don't know"

ANSWER_SYSTEM = (
    "You answer questions using ONLY the numbered context passages.\n"
    "Reply with the shortest possible answer: a name, date, number or short phrase. "
    "For yes/no questions reply only 'yes' or 'no'. No explanation, no full sentence.\n"
    f"If the context does not contain the answer, reply exactly: {IDK}"
)

_IDK_RE = re.compile(r"\b(don'?t|do not) know\b", re.IGNORECASE)


def format_context(docs: list[GradedDoc]) -> str:
    return "\n\n".join(
        f"[{i}] {d.doc.title}\n{' '.join(d.kept_sentences)}" for i, d in enumerate(docs, 1)
    )


class Orchestrator:
    """Runs plan -> retrieve -> grade -> generate for one question and returns its state.

    Phase 2 supports SINGLE only; PARALLEL/CHAINED, correction and escalation come later.
    """

    def __init__(
        self,
        planner: Planner,
        retriever: Retriever,
        grader: Grader,
        generator: Generator,
        k: int,
        llm_budget: int,
    ) -> None:
        self.planner = planner
        self.retriever = retriever
        self.grader = grader
        self.generator = generator
        self.k = k
        self.llm_budget = llm_budget

    def run(self, question: str) -> RAGState:
        state = RAGState(question=question, llm_budget=self.llm_budget)
        try:
            with state.step("plan") as d:
                state.plan = self.planner.plan(question, state)
                d.update(strategy=state.plan.strategy.value, sub_queries=state.plan.sub_queries)
            state.tried.append(state.plan.strategy)
            if state.plan.strategy is not Strategy.SINGLE:
                raise NotImplementedError(f"{state.plan.strategy} arrives in Phase 6")

            branch = Branch(query=state.plan.sub_queries[0])
            state.branches.append(branch)
            with state.step("retrieve", query=branch.query) as d:
                docs = self.retriever.retrieve(branch.query, self.k)
                d["titles"] = [doc.title for doc in docs]
            with state.step("grade") as d:
                branch.docs = [g for g in self.grader.grade(branch.query, docs, state)
                               if g.grade is not Grade.INCORRECT]
                d["kept"] = [g.doc.title for g in branch.docs]

            with state.step("generate") as d:
                state.answer = self.generator.generate(
                    ANSWER_SYSTEM,
                    f"Context:\n{format_context(branch.docs)}\n\nQuestion: {question}",
                    state,
                )
                d["answer"] = state.answer
            state.abstained = bool(_IDK_RE.search(state.answer))
        except BudgetExceeded as e:
            with state.step("abstain", reason=str(e)):
                state.answer, state.abstained = IDK, True
        return state
