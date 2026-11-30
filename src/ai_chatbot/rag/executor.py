"""Executor (Branching): runs a plan's branches. Owns the corrective loop (checkpoint A).

Correction = retry the SAME branch with better inputs (fallback retriever, rewritten query).
Escalation to a stronger strategy is NOT done here; that is the orchestrator's job.
"""

from __future__ import annotations

from ai_chatbot.rag.grader import branch_grade
from ai_chatbot.rag.models import Branch, Grade, GradedDoc, RAGState
from ai_chatbot.rag.ports import Generator, Grader, Retriever

REWRITE_SYSTEM = (
    "Rewrite the question as a short keyword search query: the key names, titles, dates and "
    "terms only. Reply with the query only, on one line."
)


class Executor:
    def __init__(
        self,
        retriever: Retriever,
        grader: Grader,
        k: int,
        fallback: Retriever | None = None,
        rewriter: Generator | None = None,
        max_retries: int = 0,
    ) -> None:
        self.retriever = retriever
        self.grader = grader
        self.k = k
        self.fallback = fallback
        self.rewriter = rewriter
        self.max_retries = max_retries if fallback is not None else 0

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
            with state.step("retrieve", query=query, attempt=attempt,
                            retriever=type(retriever).__name__) as d:
                docs = retriever.retrieve(query, self.k)
                d["titles"] = [doc.title for doc in docs]
            with state.step("grade", attempt=attempt) as d:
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
            if (action is Grade.INCORRECT or attempt > 0) and self.rewriter is not None:
                query = self._rewrite(branch.query, state)
        branch.docs = sorted(kept.values(), key=lambda g: g.relevance, reverse=True)[: self.k]

    def _rewrite(self, query: str, state: RAGState) -> str:
        with state.step("rewrite", original=query) as d:
            reply = self.rewriter.generate(REWRITE_SYSTEM, query, state)  # type: ignore[union-attr]
            rewritten = reply.splitlines()[0].strip().strip('"') if reply.strip() else query
            d["rewritten"] = rewritten
        return rewritten
