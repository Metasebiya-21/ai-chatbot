"""The Orchestrator: the only place that decides what happens next."""

from __future__ import annotations

import re

from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.models import BudgetExceeded, Branch, GradedDoc, Plan, RAGState, Strategy
from ai_chatbot.rag.planner import BRIDGE, HeuristicPlanner
from ai_chatbot.rag.ports import Generator, Planner, Verifier

IDK = "I don't know"

ANSWER_SYSTEM = (
    "You answer questions using ONLY the numbered context passages.\n"
    "Reply with the shortest possible answer: a name, date, number or short phrase, never a "
    "passage number. "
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
    "Reply on ONE line with the shortest possible answer, never a passage number. "
    "No explanation, no list.\n"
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


def escalate(plan: Plan, question: str, max_hops: int) -> Plan | None:
    """The next STRONGER plan after a failed verification, or None if there is none.

    SINGLE -> PARALLEL (if the question names two entities) or CHAINED;
    PARALLEL -> CHAINED; CHAINED with n hops -> n+1 hops, up to max_hops.
    Escalated hops reuse the generic template '{bridge} <question>' (no extra LLM call).
    """
    generic = f"{BRIDGE} {question}"
    if plan.strategy is Strategy.SINGLE:
        routed = HeuristicPlanner().plan(question, RAGState(question, llm_budget=0))
        if routed.strategy is Strategy.PARALLEL:
            return Plan(Strategy.PARALLEL, routed.sub_queries, "escalated from SINGLE")
        return Plan(Strategy.CHAINED, (question, generic), "escalated from SINGLE")
    if plan.strategy is Strategy.PARALLEL:
        return Plan(Strategy.CHAINED, (question, generic), "escalated from PARALLEL")
    if len(plan.sub_queries) < max_hops:
        return Plan(Strategy.CHAINED, (*plan.sub_queries, generic), "escalated: one more hop")
    return None


class Orchestrator:
    """Owns all control flow: plan -> execute -> synthesize -> verify -> escalate or abstain.

    Correction (retrying a branch) happens inside the executor; ESCALATION (switching to a
    stronger strategy after the answer fails verification) happens only here.
    """

    def __init__(
        self,
        planner: Planner,
        executor: Executor,
        generator: Generator,
        llm_budget: int,
        verifier: Verifier | None = None,
        max_hops: int = 3,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.generator = generator
        self.llm_budget = llm_budget
        self.verifier = verifier
        self.max_hops = max_hops

    def run(self, question: str) -> RAGState:
        state = RAGState(question=question, llm_budget=self.llm_budget)
        try:
            with state.step("plan") as d:
                plan: Plan | None = self.planner.plan(question, state)
                d.update(strategy=plan.strategy.value, sub_queries=plan.sub_queries)
            while plan is not None:
                state.plan = plan
                state.tried.append(plan.strategy)
                state.branches = self.executor.run(plan, state)
                state.answer = self._generate(question, state)
                if self.verifier is None:
                    break
                with state.step("verify", strategy=plan.strategy.value) as d:
                    evidence = [g for b in state.branches for g in b.docs]
                    state.verify = self.verifier.verify(question, state.answer, evidence, state)
                    d.update(passed=state.verify.passed, grounded=state.verify.grounded,
                             complete=state.verify.complete,
                             groundedness=round(state.verify.groundedness, 4),
                             reason=state.verify.reason)
                if state.verify.passed:
                    break
                plan = escalate(plan, question, self.max_hops)
                with state.step("escalate", rejected=state.answer,
                                to=plan.strategy.value if plan else None) as d:
                    if plan is not None:
                        d["sub_queries"] = plan.sub_queries
            if plan is None:  # the strongest strategy also failed verification
                with state.step("abstain", reason="top strategy failed verification",
                                last_answer=state.answer):
                    state.answer, state.abstained = IDK, True
            state.abstained = state.abstained or bool(_IDK_RE.search(state.answer or ""))
        except BudgetExceeded as e:
            with state.step("abstain", reason=str(e), last_answer=state.answer):
                state.answer, state.abstained = IDK, True
        return state

    def _generate(self, question: str, state: RAGState) -> str:
        with state.step("generate") as d:
            # SINGLE (no sub-answers) keeps the baseline prompt, so results stay comparable.
            synthesizing = any(b.answer for b in state.branches)
            reply = self.generator.generate(
                SYNTHESIS_SYSTEM if synthesizing else ANSWER_SYSTEM,
                synthesis_prompt(question, state.branches), state,
            )
            answer = reply.strip().splitlines()[0] if synthesizing and reply.strip() else reply
            d["answer"] = answer
        return answer
