"""Verifier adapters (Corrective B): is the answer grounded in the evidence, and complete?

Runs after generation. A failed check makes the orchestrator escalate or abstain; the verifier
itself never retries anything.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Protocol

import numpy as np

from ai_chatbot.rag.models import GradedDoc, RAGState, Strategy, VerifyResult
from ai_chatbot.rag.ports import Generator

_YES_NO = {"yes", "no"}
_YESNO_Q = re.compile(r"^(are|were|is|was|do|does|did|can|could|has|have|had)\b", re.I)
_WHEN_Q = re.compile(r"^(when\b|in what year|what year|which year)|\bwhat year\b", re.I)
_HOW_MANY_Q = re.compile(r"\bhow (many|much|long|old)\b", re.I)
_WHO_WHICH_Q = re.compile(r"^(who|whom|which)\b", re.I)
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_ONLY_DATE = re.compile(rf"^[\d\s,./-]*(({_MONTHS})[\s,]*[\d\s,./-]*)?$", re.I)
_NUMBER_WORDS = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
                           r"twelve|twenty|thirty|forty|fifty|hundred|thousand|million)\b", re.I)
_IDK = re.compile(r"\b(don'?t|do not) know\b|^unknown$", re.I)


def completeness(question: str, answer: str, state: RAGState) -> str:
    """Return '' if the answer looks complete, else why not. No LLM: cheap structural checks.

    - every planned hop ran and every parallel branch found its sub-answer
    - the answer's shape fits the question ('when' needs a number, 'who' is not a bare date)
    """
    a, q = answer.strip(), question.strip()
    if not a or _IDK.search(a):
        return "no answer"
    plan = state.plan
    if plan is not None and plan.strategy is Strategy.CHAINED and \
            len(state.branches) < len(plan.sub_queries):
        return f"chain stopped after {len(state.branches)} of {len(plan.sub_queries)} hops"
    if plan is not None and plan.strategy is Strategy.PARALLEL and any(
        not b.answer or _IDK.search(b.answer) for b in state.branches
    ):
        return "a parallel branch found no sub-answer"
    if _YESNO_Q.search(q) and " or " not in q and a.lower().strip(".") not in _YES_NO:
        return "yes/no question without a yes/no answer"
    if (_WHEN_Q.search(q) or _HOW_MANY_Q.search(q)) and not _NUMBER_WORDS.search(a):
        return "number/date question without a number"
    if _WHO_WHICH_Q.search(q) and _ONLY_DATE.fullmatch(a):
        return "who/which question answered with a date or number"
    return ""


class EntailmentScorer(Protocol):
    def entailment(self, pairs: list[tuple[str, str]]) -> np.ndarray: ...


class NLIScorer:
    """P(entailment) for (premise, hypothesis) pairs.

    The label order differs between NLI models, so the entailment index is read from the
    model config instead of assumed.
    """

    def __init__(self, model_name: str) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        # shortcut: CPU only. DeBERTa-v3 crashed on Apple MPS mid-batch ("gather: index -1 is out
        # of bounds"), not reproducible per pair; upgrade: retry MPS on a newer torch.
        self._ce = CrossEncoder(model_name, device="cpu")
        labels = {v.lower(): int(k) for k, v in self._ce.model.config.id2label.items()}
        self._entail = labels["entailment"]
        self._softmax = torch.nn.Softmax(dim=-1)

    def entailment(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0)
        probs = self._ce.predict(pairs, batch_size=32, activation_fn=self._softmax)
        return np.asarray(probs)[:, self._entail]


RESTATE_SYSTEM = (
    "Rewrite the question and its answer as ONE plain declarative sentence that states the "
    "answer as a fact. Keep the answer's exact words. Reply with the sentence only.\n"
    "Example: Question: Who directed Jaws? Answer: Steven Spielberg\n"
    "Sentence: Jaws was directed by Steven Spielberg.\n"
    "Example: Question: Were A and B both born in Ohio? Answer: no\n"
    "Sentence: A and B were not both born in Ohio."
)


def template_hypothesis(question: str, answer: str) -> str:
    """Fallback only: measured P(entailment) ~0.002 for a correct answer, because NLI models
    judge statements and this is a question with a fragment appended."""
    return f"{question.strip()} {answer.strip()}"


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def hypothesis(question: str, answer: str, restater: Generator | None, state: RAGState) -> str:
    """A declarative sentence stating the answer, written by the LLM (one call).

    The sentence must still contain the answer (except yes/no, which it turns into a
    statement); otherwise the LLM may have answered the question itself, and NLI would then
    check the LLM's answer instead of ours, so we fall back to the template.
    """
    if restater is None:
        return template_hypothesis(question, answer)
    reply = restater.generate(RESTATE_SYSTEM, f"Question: {question}\nAnswer: {answer}", state)
    sentence = reply.strip().splitlines()[0].removeprefix("Sentence:").strip() if reply.strip() \
        else ""
    is_yes_no = answer.strip().lower().strip(".") in _YES_NO
    if sentence and (is_yes_no or _norm(answer) in _norm(sentence)):
        return sentence
    return template_hypothesis(question, answer)


def premises(evidence: list[GradedDoc], max_docs: int) -> list[str]:
    """Each doc alone, plus each pair of docs: a bridge answer is only entailed by two
    paragraphs together (hop 1 names the entity, hop 2 states the fact about it)."""
    texts = [f"{g.doc.title}. {' '.join(g.kept_sentences)}"
             for g in sorted(evidence, key=lambda g: g.relevance, reverse=True)[:max_docs]]
    return texts + [f"{a} {b}" for a, b in combinations(texts, 2)]


class NLIVerifier:
    def __init__(
        self,
        scorer: EntailmentScorer,
        threshold: float,
        restater: Generator | None = None,
        max_docs: int = 6,
    ) -> None:
        self.scorer = scorer
        self.threshold = threshold
        self.restater = restater
        self.max_docs = max_docs

    def groundedness(
        self, question: str, answer: str, evidence: list[GradedDoc], state: RAGState
    ) -> tuple[float, str]:
        """Max P(entailment) of the answer statement over single docs and doc pairs."""
        hyp = hypothesis(question, answer, self.restater, state)
        scores = self.scorer.entailment([(p, hyp) for p in premises(evidence, self.max_docs)])
        return (float(scores.max()) if len(scores) else 0.0), hyp

    def verify(
        self, question: str, answer: str, evidence: list[GradedDoc], state: RAGState
    ) -> VerifyResult:
        missing = completeness(question, answer, state)
        if missing == "no answer":  # nothing to ground; skip the LLM restatement
            return VerifyResult(False, False, 0.0, (answer,), missing)
        score, hyp = self.groundedness(question, answer, evidence, state)
        grounded = score >= self.threshold
        reason = "; ".join(r for r in (
            missing, "" if grounded else f"not entailed by evidence ({score:.2f}): {hyp}") if r)
        return VerifyResult(grounded, not missing, score, () if grounded else (hyp,), reason)
