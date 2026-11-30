"""Executor (Branching): runs a plan's branches. Owns the corrective loop (checkpoint A).

Correction = retry the SAME branch with better inputs (fallback retriever, rewritten query).
Escalation to a stronger strategy is NOT done here; that is the orchestrator's job.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from ai_chatbot.rag.grader import branch_grade
from ai_chatbot.rag.models import Branch, Grade, GradedDoc, Plan, RAGState, Strategy
from ai_chatbot.rag.planner import BRIDGE
from ai_chatbot.rag.ports import Generator, Grader, Retriever

REWRITE_SYSTEM = (
    "Rewrite the question as a short keyword search query: the key names, titles, dates and "
    "terms only. Reply with the query only, on one line."
)
SUB_ANSWER_SYSTEM = (
    "Answer the query using ONLY the passages. Reply with a short phrase, no full sentence. "
    "If the passages do not say, reply exactly: unknown"
)
BRIDGE_SYSTEM = (
    "Read the passages and reply with ONLY the name of the person, place, work or thing that "
    "the query asks for, exactly as written in the passages. No other words. "
    "If the passages do not say, reply exactly: unknown"
)


def format_passages(docs: list[GradedDoc]) -> str:
    return "\n\n".join(f"{d.doc.title}: {' '.join(d.kept_sentences)}" for d in docs)


def _normalize(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


class Executor:
    def __init__(
        self,
        retriever: Retriever,
        grader: Grader,
        k: int,
        fallback: Retriever | None = None,
        llm: Generator | None = None,
        max_retries: int = 0,
        max_branches: int = 4,
        max_hops: int = 3,
        branching: bool = True,
    ) -> None:
        self.retriever = retriever
        self.grader = grader
        self.k = k
        self.fallback = fallback
        self.llm = llm
        self.max_retries = max_retries if fallback is not None else 0
        self.max_branches = max_branches
        self.max_hops = max_hops
        self.branching = branching  # False only for the '+adaptive' ablation row

    # ---- strategies ---------------------------------------------------------------------

    def run(self, plan: Plan, state: RAGState) -> list[Branch]:
        if not self.branching:
            return self._retrieve_only(plan, state)
        if plan.strategy is Strategy.PARALLEL:
            return self._parallel(plan.sub_queries[: self.max_branches], state)
        if plan.strategy is Strategy.CHAINED:
            return self._chained(plan.sub_queries[: self.max_hops], state)
        branch = Branch(plan.sub_queries[0])
        self.run_branch(branch, state)
        return [branch]

    def _retrieve_only(self, plan: Plan, state: RAGState) -> list[Branch]:
        """Ablation: use the planner's queries for retrieval only, merged into one context, with
        no sub-answers and no bridge hops. Separates what planning adds from what branching adds.
        {bridge} hops cannot run without hop 1's answer, so CHAINED retrieves hop 1 + the question.
        """
        queries = [q for q in plan.sub_queries if BRIDGE not in q]
        if plan.strategy is Strategy.CHAINED:
            queries.append(state.question)
        branches = [Branch(q) for q in dict.fromkeys(queries)][: self.max_branches]
        for branch in branches:
            self.run_branch(branch, state)
        return branches

    def _parallel(self, queries: tuple[str, ...], state: RAGState) -> list[Branch]:
        """Independent sub-queries run concurrently; each gets its own short sub-answer, so the
        final step compares two facts instead of reasoning over ten paragraphs at once."""
        branches = [Branch(q) for q in queries]

        def work(branch: Branch) -> None:
            self.run_branch(branch, state)
            branch.answer = self._ask(SUB_ANSWER_SYSTEM, branch, state, "sub_answer")

        with ThreadPoolExecutor(max_workers=len(branches)) as pool:
            list(pool.map(work, branches))  # list() re-raises a worker's exception here
        return branches

    def _chained(self, templates: tuple[str, ...], state: RAGState) -> list[Branch]:
        """Hop by hop: each hop's answer (the bridge entity) fills the next hop's {bridge}.

        The bridge must appear verbatim in the hop's evidence. A 3B model will happily name an
        entity from its own memory; a bridge not grounded in retrieved text would send the next
        hop to search for something the corpus never said, so the chain stops instead.
        """
        branches: list[Branch] = []
        bridge: str | None = None
        for hop, template in enumerate(templates):
            if hop > 0:
                if bridge is None:
                    break
                query = template.replace(BRIDGE, bridge)
            else:
                query = template
            branch = Branch(query, hop=hop)
            branches.append(branch)
            self.run_branch(branch, state)
            if hop < len(templates) - 1:
                bridge = self._extract_bridge(branch, state)
                branch.answer = bridge
        return branches

    def _extract_bridge(self, branch: Branch, state: RAGState) -> str | None:
        entity = self._ask(BRIDGE_SYSTEM, branch, state, "bridge").strip(" .\"'")
        evidence = _normalize(" ".join(f"{d.doc.title} {' '.join(d.kept_sentences)}"
                                       for d in branch.docs))
        grounded = bool(entity) and entity.lower() != "unknown" and \
            _normalize(entity) in evidence
        with state.step("bridge_check", hop=branch.hop, entity=entity, grounded=grounded):
            pass
        return entity if grounded else None

    def _ask(self, system: str, branch: Branch, state: RAGState, step: str) -> str:
        assert self.llm is not None, "PARALLEL/CHAINED need an llm"
        with state.step(step, hop=branch.hop, query=branch.query) as d:
            reply = self.llm.generate(
                system, f"Passages:\n{format_passages(branch.docs)}\n\nQuery: {branch.query}", state
            )
            d["answer"] = reply.strip().splitlines()[0] if reply.strip() else ""
        return d["answer"]

    # ---- one branch: retrieve + grade + correct ---------------------------------------------

    def run_branch(self, branch: Branch, state: RAGState) -> None:
        """Fill `branch.docs` with up to k graded docs, retrying while the retrieval is not CORRECT.

        Every attempt is graded against the branch's ORIGINAL query: the rewrite is a search
        trick, but relevance must be judged against what we actually need to know.
        AMBIGUOUS -> keep its docs, re-retrieve with the fallback (same query first).
        INCORRECT -> discard, rewrite the query, re-retrieve with the fallback.
        """
        query, retriever = branch.query, self.retriever
        kept: dict[int, GradedDoc] = {}
        for attempt in range(self.max_retries + 1):
            with state.step("retrieve", query=query, attempt=attempt, hop=branch.hop,
                            retriever=type(retriever).__name__) as d:
                docs = retriever.retrieve(query, self.k)
                d["titles"] = [doc.title for doc in docs]
            with state.step("grade", attempt=attempt, hop=branch.hop) as d:
                graded = self.grader.grade(branch.query, docs, state)
                action = branch_grade(graded)
                d["action"] = action.value
                d["grades"] = {g.doc.title: [g.grade.value, round(g.relevance, 4)] for g in graded}
            for g in graded:
                if g.grade is not Grade.INCORRECT and (
                    g.doc.doc_id not in kept or g.relevance > kept[g.doc.doc_id].relevance
                ):
                    kept[g.doc.doc_id] = g
            if action is Grade.CORRECT or attempt == self.max_retries:
                break
            branch.retries += 1
            retriever = self.fallback  # type: ignore[assignment]
            # The fallback with the same query was already tried after attempt 0, so rewrite.
            if (action is Grade.INCORRECT or attempt > 0) and self.llm is not None:
                query = self._rewrite(branch.query, state)
        branch.docs = sorted(kept.values(), key=lambda g: g.relevance, reverse=True)[: self.k]

    def _rewrite(self, query: str, state: RAGState) -> str:
        with state.step("rewrite", original=query) as d:
            reply = self.llm.generate(REWRITE_SYSTEM, query, state)  # type: ignore[union-attr]
            rewritten = reply.splitlines()[0].strip().strip('"') if reply.strip() else query
            d["rewritten"] = rewritten
        return rewritten
