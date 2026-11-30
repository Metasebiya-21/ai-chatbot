"""Corrective layer A with fakes: scorer, retrievers and LLM are all stubs."""

import numpy as np

from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.grader import CrossEncoderGrader, branch_grade
from ai_chatbot.rag.models import Branch, Doc, Grade, GradedDoc, RAGState


def doc(i: int, title: str, n_sents: int = 1) -> Doc:
    sents = tuple(f"{title} sentence {j}." for j in range(n_sents))
    return Doc(i, title, " ".join(sents), sents)


GOOD, MEH, BAD = doc(0, "Good"), doc(1, "Meh"), doc(2, "Bad")


class FakeScorer:
    """Scores by the title found in the text; sentence scores by trailing digit."""

    TITLE = {"Good": 0.95, "Meh": 0.3, "Bad": 0.001, "Long": 0.9}

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        out = []
        for _, text in pairs:
            if text.startswith("Long: "):  # sentence-level refine call
                out.append(float(text.rstrip(".")[-1]) / 10)
            else:
                out.append(next(v for k, v in self.TITLE.items() if text.startswith(k)))
        return np.array(out)


class FakeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[str] = []

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        self.calls.append(user)
        return self.replies.pop(0)


class ListRetriever:
    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[Doc]:
        self.queries.append(query)
        return self.docs[:k]


def grader(judge: FakeLLM | None = None) -> CrossEncoderGrader:
    return CrossEncoderGrader(FakeScorer(), upper=0.85, lower=0.0025, judge=judge)


def state() -> RAGState:
    return RAGState(question="q", llm_budget=10)


def test_doc_grades_and_discard() -> None:
    graded = grader().grade("q", [BAD, MEH, GOOD], state())
    assert [(g.doc.title, g.grade) for g in graded] == [
        ("Good", Grade.CORRECT), ("Meh", Grade.AMBIGUOUS), ("Bad", Grade.INCORRECT)
    ]
    assert graded[2].kept_sentences == ()  # discarded docs are not refined


def test_branch_grade_crag_rule() -> None:
    g = lambda grade: GradedDoc(GOOD, grade, 0.5)  # noqa: E731
    assert branch_grade([g(Grade.INCORRECT), g(Grade.CORRECT)]) is Grade.CORRECT
    assert branch_grade([g(Grade.INCORRECT), g(Grade.AMBIGUOUS)]) is Grade.AMBIGUOUS
    assert branch_grade([g(Grade.INCORRECT)]) is Grade.INCORRECT
    assert branch_grade([]) is Grade.INCORRECT


def test_llm_judges_only_ambiguous_branches() -> None:
    llm = FakeLLM("Yes.")
    s = state()
    assert grader(llm).grade("q", [GOOD, MEH], s) and llm.calls == []  # already CORRECT
    graded = grader(llm).grade("q", [MEH, BAD], s)
    assert graded[0].grade is Grade.CORRECT and s.llm_calls == 1


def test_refine_keeps_first_and_best_sentences() -> None:
    long = doc(3, "Long", n_sents=6)  # sentence j scores j/10, so 5 and 4 are best
    kept = grader().refine("q", long)
    assert kept == (long.sentences[0], long.sentences[4], long.sentences[5])


def test_executor_stops_when_correct() -> None:
    fallback = ListRetriever([GOOD])
    ex = Executor(ListRetriever([GOOD, BAD]), grader(), k=5, fallback=fallback, max_retries=2)
    b = Branch("q")
    ex.run_branch(b, state())
    assert b.retries == 0 and fallback.queries == [] and [g.doc.title for g in b.docs] == ["Good"]


def test_executor_incorrect_rewrites_and_uses_fallback() -> None:
    llm = FakeLLM("good keywords")
    fallback = ListRetriever([GOOD])
    ex = Executor(ListRetriever([BAD]), grader(), k=5, fallback=fallback, rewriter=llm,
                  max_retries=2)
    b, s = Branch("orig"), state()
    ex.run_branch(b, s)
    assert fallback.queries == ["good keywords"] and b.retries == 1
    assert [g.doc.title for g in b.docs] == ["Good"]
    assert [e.step for e in s.trace] == ["retrieve", "grade", "rewrite", "retrieve", "grade"]


def test_executor_ambiguous_keeps_docs_and_retries_same_query_first() -> None:
    llm = FakeLLM("no", "no", "rewritten", "no")  # judge, judge, rewrite, judge
    fallback = ListRetriever([MEH])
    ex = Executor(ListRetriever([MEH, BAD]), grader(llm), k=5, fallback=fallback, rewriter=llm,
                  max_retries=2)
    b = Branch("orig")
    ex.run_branch(b, state())
    assert fallback.queries == ["orig", "rewritten"] and b.retries == 2
    assert [g.doc.title for g in b.docs] == ["Meh"]  # kept, deduplicated, Bad discarded
