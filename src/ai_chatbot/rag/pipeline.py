"""The Orchestrator: the only place that decides what happens next."""

from __future__ import annotations

import re

from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.models import BudgetExceeded, Branch, GradedDoc, RAGState
from ai_chatbot.rag.ports import Generator, Planner

IDK = "I don't know"

ANSWER_SYSTEM = (
    "You answer questions using ONLY the numbered context passages.\n"
    "Reply with the shortest possible answer: a name, date, number or short phrase. "
    "For yes/no questions reply only 'yes' or 'no'. No explanation, no full sentence.\n"
    f"If the context does not contain the answer, reply exactly: {IDK}"
)

SYNTHESIS_SYSTEM = (
    "You answer questions using ONLY the numbered context passages.\n"
    "'Found so far' lists results of earlier search steps. They can be wrong: use one only "
    "where the context passages support it.\n"
    "Answer the original question in the form it asks for: for 'who' or 'which' questions give "
    "the name of the person or thing, not a date or attribute; for yes/no questions reply only "
    "'yes' or 'no'.\n"
    "Reply on ONE line with the shortest possible answer. No explanation, no list.\n"
    f"If the context does not contain the answer, reply exactly: {IDK}"
)

_IDK_RE = re.compile(r"\b(don'?t|do not) know\b", re.IGNORECASE)


def format_context(docs: list[GradedDoc]) -> str:
    return "\n\n".join(
        f"[{i}] {d.doc.title}\n{' '.join(d.kept_sentences)}" for i, d in enumerate(docs, 1)
    )


def synthesis_prompt(question: str, branches: list[Branch]) -> str:
    """Sub-answers first (as 'found so far' facts), then the merged evidence, deduplicated.

    With one SINGLE branch there are no sub-answers and this equals the baseline prompt.
    """
    facts = [f"- {b.query}: {b.answer}" for b in branches if b.answer]
    seen: set[int] = set()
    docs = [g for b in branches for g in b.docs
            if not (g.doc.doc_id in seen or seen.add(g.doc.doc_id))]
    found = "Found so far:\n" + "\n".join(facts) + "\n\n" if facts else ""
    return f"{found}Context:\n{format_context(docs)}\n\nQuestion: {question}"


class Orchestrator:
    """Runs plan -> execute (branches, each with retrieve + grade + correct) -> synthesize.

    Escalation and abstention on a failed verification arrive in Phase 7.
    """

    def __init__(
        self, planner: Planner, executor: Executor, generator: Generator, llm_budget: int
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.generator = generator
        self.llm_budget = llm_budget

    def run(self, question: str) -> RAGState:
        state = RAGState(question=question, llm_budget=self.llm_budget)
        try:
            with state.step("plan") as d:
                state.plan = self.planner.plan(question, state)
                d.update(strategy=state.plan.strategy.value, sub_queries=state.plan.sub_queries)
            state.tried.append(state.plan.strategy)
            state.branches = self.executor.run(state.plan, state)

            with state.step("generate") as d:
                # SINGLE (no sub-answers) keeps the baseline prompt, so results stay comparable.
                synthesizing = any(b.answer for b in state.branches)
                reply = self.generator.generate(
                    SYNTHESIS_SYSTEM if synthesizing else ANSWER_SYSTEM,
                    synthesis_prompt(question, state.branches), state,
                )
                state.answer = reply.strip().splitlines()[0] if synthesizing and reply.strip() \
                    else reply
                d["answer"] = state.answer
            state.abstained = bool(_IDK_RE.search(state.answer))
        except BudgetExceeded as e:
            with state.step("abstain", reason=str(e)):
                state.answer, state.abstained = IDK, True
        return state
