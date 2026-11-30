"""Corrective B (verifier) and escalation, with fakes only."""

import numpy as np
import pytest

from ai_chatbot.rag.executor import Executor
from ai_chatbot.rag.grader import PassThroughGrader
from ai_chatbot.rag.models import Branch, Doc, GradedDoc, Grade, Plan, RAGState, Strategy, VerifyResult
from ai_chatbot.rag.pipeline import IDK, Orchestrator, escalate
from ai_chatbot.rag.planner import TrivialPlanner
from ai_chatbot.rag.verifier import NLIVerifier, completeness, premises

TEMPLE = Doc(0, "Shirley Temple", "She was Chief of Protocol.", ("She was Chief of Protocol.",))
KISS = Doc(1, "Kiss and Tell", "Starring Shirley Temple.", ("Starring Shirley Temple.",))


def state(plan: Plan | None = None, branches: list[Branch] | None = None) -> RAGState:
    s = RAGState("q", llm_budget=10, plan=plan)
    s.branches = branches or []
    return s


@pytest.mark.parametrize("question, answer, problem", [
    ("Who directed Jaws?", "Steven Spielberg", ""),
    ("Who directed Jaws?", "I don't know", "no answer"),
    ("Were A and B both American?", "American", "yes/no"),
    ("Were A and B both American?", "yes", ""),
    ("When was Jaws released?", "summer", "number/date"),
    ("How many seats does it have?", "3,677", ""),
    ("Who was born earlier, A or B?", "25 January 1882", "who/which"),
])
def test_completeness_answer_shape(question: str, answer: str, problem: str) -> None:
    reason = completeness(question, answer, state())
    assert (problem in reason) if problem else reason == ""


def test_completeness_structure() -> None:
    chained = Plan(Strategy.CHAINED, ("a", "{bridge} b"))
    assert "chain stopped" in completeness("Who?", "X", state(chained, [Branch("a")]))
    parallel = Plan(Strategy.PARALLEL, ("a", "b"))
    branches = [Branch("a", answer="1900"), Branch("b", answer="unknown")]
    assert "parallel branch" in completeness("Who?", "X", state(parallel, branches))


def test_premises_include_pairs() -> None:
    ev = [GradedDoc(KISS, Grade.CORRECT, 0.9, KISS.sentences),
          GradedDoc(TEMPLE, Grade.CORRECT, 0.5, TEMPLE.sentences)]
    ps = premises(ev, max_docs=6)
    assert len(ps) == 3 and ps[2] == "Kiss and Tell. Starring Shirley Temple. " \
                                      "Shirley Temple. She was Chief of Protocol."


class FakeNLI:
    """Entailed only if one premise holds both 'Starring Shirley Temple' and the stated answer."""

    def entailment(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([float("Starring Shirley Temple" in p and h.startswith("She held")
                               and h.removeprefix("She held ").rstrip(".") in p) for p, h in pairs])


class Restater:
    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        return self.reply or f"Sentence: She held {user.split('Answer: ')[1]}."


EVIDENCE = [GradedDoc(KISS, Grade.CORRECT, 0.9, KISS.sentences),
            GradedDoc(TEMPLE, Grade.CORRECT, 0.5, TEMPLE.sentences)]


def test_nli_verifier_grounded_needs_two_docs() -> None:
    v = NLIVerifier(FakeNLI(), threshold=0.5, restater=Restater())
    s = state()
    assert v.verify("Which position?", "Chief of Protocol", EVIDENCE, s).passed
    assert s.llm_calls == 1
    bad = v.verify("Which position?", "Ambassador", EVIDENCE, s)
    assert not bad.grounded and "She held Ambassador." in bad.reason


def test_restatement_must_keep_the_answer() -> None:
    # The LLM 'restates' with a different answer -> fall back to the template, not entailed.
    v = NLIVerifier(FakeNLI(), threshold=0.5, restater=Restater("She held Ambassador."))
    assert not v.verify("Which position?", "Chief of Protocol", EVIDENCE, state()).grounded


def test_no_answer_skips_llm() -> None:
    s = state()
    r = NLIVerifier(FakeNLI(), 0.5, restater=Restater()).verify("Who?", "I don't know", [], s)
    assert not r.passed and s.llm_calls == 0


def test_escalation_ladder() -> None:
    q = "What position did the actress hold?"
    single = Plan(Strategy.SINGLE, (q,))
    chained = escalate(single, q, max_hops=3)
    assert chained.strategy is Strategy.CHAINED and chained.sub_queries == (q, "{bridge} " + q)
    assert len(escalate(chained, q, max_hops=3).sub_queries) == 3
    assert escalate(Plan(Strategy.CHAINED, ("a", "b", "c")), q, max_hops=3) is None
    comp = "Who died first, A or B?"
    assert escalate(Plan(Strategy.SINGLE, (comp,)), comp, 3).sub_queries == ("A", "B")


class ListRetriever:
    def retrieve(self, query: str, k: int) -> list[Doc]:
        return [KISS, TEMPLE]


class CountingLLM:
    def __init__(self) -> None:
        self.n = 0

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        self.n += 1
        return "Shirley Temple" if "ONLY the name" in system else f"answer {self.n}"


class ScriptedVerifier:
    def __init__(self, *passes: bool) -> None:
        self.passes = list(passes)

    def verify(self, question, answer, evidence, state) -> VerifyResult:  # noqa: ANN001
        ok = self.passes.pop(0)
        return VerifyResult(ok, True, 1.0 if ok else 0.0, reason="" if ok else "nope")


def orchestrator(verifier: ScriptedVerifier, budget: int = 20) -> Orchestrator:
    llm = CountingLLM()
    ex = Executor(ListRetriever(), PassThroughGrader(), k=5, llm=llm, max_hops=3)
    return Orchestrator(TrivialPlanner(), ex, llm, budget, verifier=verifier, max_hops=3)


def test_escalates_until_verified() -> None:
    s = orchestrator(ScriptedVerifier(False, True)).run("What position?")
    assert s.tried == [Strategy.SINGLE, Strategy.CHAINED] and not s.abstained
    assert [e.step for e in s.trace].count("escalate") == 1


def test_abstains_when_top_strategy_fails() -> None:
    s = orchestrator(ScriptedVerifier(False, False, False)).run("What position?")
    assert s.tried == [Strategy.SINGLE, Strategy.CHAINED, Strategy.CHAINED]
    assert s.abstained and s.answer == IDK
    abstain = s.trace[-1]
    assert abstain.step == "abstain" and abstain.detail["last_answer"].startswith("answer")


def test_abstains_when_budget_runs_out_mid_escalation() -> None:
    s = orchestrator(ScriptedVerifier(False, False, False), budget=3).run("What position?")
    assert s.abstained and "budget" in s.trace[-1].detail["reason"]
