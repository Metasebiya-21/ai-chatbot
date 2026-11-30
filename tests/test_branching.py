"""Branching executor, guided planner and synthesis, with fakes only."""

import threading

from ai_chatbot.rag.executor import BRIDGE_SYSTEM, SUB_ANSWER_SYSTEM, Executor
from ai_chatbot.rag.grader import PassThroughGrader
from ai_chatbot.rag.models import Branch, Doc, Plan, RAGState, Strategy
from ai_chatbot.rag.pipeline import synthesis_prompt
from ai_chatbot.rag.planner import GuidedPlanner

KISS = Doc(0, "Kiss and Tell", "A film starring Shirley Temple as Corliss Archer.",
           ("A film starring Shirley Temple as Corliss Archer.",))
TEMPLE = Doc(1, "Shirley Temple", "Shirley Temple was Chief of Protocol.",
             ("Shirley Temple was Chief of Protocol.",))
WOOD = Doc(2, "Ed Wood", "Ed Wood was an American filmmaker.",
           ("Ed Wood was an American filmmaker.",))


class KeywordRetriever:
    """Returns docs whose title shares a word with the query."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self._lock = threading.Lock()

    def retrieve(self, query: str, k: int) -> list[Doc]:
        with self._lock:
            self.queries.append(query)
        words = set(query.lower().split())
        return [d for d in (KISS, TEMPLE, WOOD) if words & set(d.title.lower().split())][:k]


class ScriptedLLM:
    """Replies by prompt type; `bridge` is what it claims the bridge entity is."""

    def __init__(self, bridge: str = "Shirley Temple", plan: str = "") -> None:
        self.bridge = bridge
        self.plan = plan

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        if system == BRIDGE_SYSTEM:
            return self.bridge
        if system == SUB_ANSWER_SYSTEM:
            return "American" if "Wood" in user else "unknown"
        return self.plan


def executor(llm: ScriptedLLM) -> tuple[Executor, KeywordRetriever]:
    r = KeywordRetriever()
    return Executor(r, PassThroughGrader(), k=5, llm=llm), r


def test_chained_fills_bridge_from_hop_one() -> None:
    ex, r = executor(ScriptedLLM(bridge="Shirley Temple."))
    plan = Plan(Strategy.CHAINED, ("Kiss and Tell actress", "{bridge} position"))
    branches = ex.run(plan, RAGState("q", llm_budget=5))
    assert r.queries == ["Kiss and Tell actress", "Shirley Temple position"]
    assert [b.hop for b in branches] == [0, 1] and branches[0].answer == "Shirley Temple"


def test_chained_stops_on_ungrounded_bridge() -> None:
    ex, r = executor(ScriptedLLM(bridge="Judy Garland"))  # not in hop-1 evidence
    state = RAGState("q", llm_budget=5)
    branches = ex.run(Plan(Strategy.CHAINED, ("Kiss and Tell actress", "{bridge} job")), state)
    assert len(branches) == 1 and r.queries == ["Kiss and Tell actress"]
    check = next(e for e in state.trace if e.step == "bridge_check")
    assert check.detail == {"hop": 0, "entity": "Judy Garland", "grounded": False}


def test_parallel_runs_every_branch_with_sub_answers() -> None:
    ex, r = executor(ScriptedLLM())
    state = RAGState("q", llm_budget=5)
    branches = ex.run(Plan(Strategy.PARALLEL, ("Ed Wood nationality", "Shirley Temple")), state)
    assert sorted(r.queries) == ["Ed Wood nationality", "Shirley Temple"]
    assert [b.answer for b in branches] == ["American", "unknown"]  # plan order is kept
    assert state.llm_calls == 2


def test_synthesis_prompt_dedupes_docs_and_lists_facts() -> None:
    ex, _ = executor(ScriptedLLM())
    a, b = Branch("Shirley Temple role"), Branch("Shirley Temple job")
    for br in (a, b):
        ex.run_branch(br, RAGState("q", llm_budget=1))
    a.answer = "actress"
    prompt = synthesis_prompt("What job?", [a, b])
    assert "Found so far:\n- Shirley Temple role: actress" in prompt
    assert prompt.count("Shirley Temple was Chief of Protocol.") == 1


def test_guided_planner_keeps_heuristic_strategy() -> None:
    # LLM says SINGLE, but the heuristic routes a "X or Y" question to PARALLEL.
    llm = ScriptedLLM(plan='{"strategy": "SINGLE", "sub_queries": ["A birth", "B birth"]}')
    p = GuidedPlanner(llm, 4, 3).plan("Who was born first, A or B?", RAGState("q", 5))
    assert p.strategy is Strategy.PARALLEL and p.sub_queries == ("A birth", "B birth")


def test_guided_planner_falls_back_on_invalid_queries() -> None:
    llm = ScriptedLLM(plan='{"sub_queries": ["only one"]}')
    p = GuidedPlanner(llm, 4, 3).plan("Who was born first, A or B?", RAGState("q", 5))
    assert p.sub_queries == ("A", "B") and p.reason.startswith("fallback (PARALLEL needs")


def test_retrieve_only_ablation_skips_sub_answers_and_hops() -> None:
    llm = ScriptedLLM()
    ex, r = executor(llm)
    ex.branching = False
    state = RAGState("Kiss and Tell job?", llm_budget=5)
    branches = ex.run(Plan(Strategy.CHAINED, ("Kiss and Tell actress", "{bridge} job")), state)
    assert r.queries == ["Kiss and Tell actress", "Kiss and Tell job?"]
    assert all(b.answer is None for b in branches) and state.llm_calls == 0
