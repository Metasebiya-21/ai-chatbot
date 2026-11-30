"""Planners with fakes: no LLM."""

import pytest

from ai_chatbot.rag.models import RAGState, Strategy
from ai_chatbot.rag.planner import HeuristicPlanner, LLMPlanner, PlanError, parse_plan


def state() -> RAGState:
    return RAGState(question="q", llm_budget=5)


@pytest.mark.parametrize("question, entities", [
    ("Who died first, George Archainbaud or Ralph Murphy?", ("George Archainbaud", "Ralph Murphy")),
    ("Were Scott Derrickson and Ed Wood of the same nationality?", ("Scott Derrickson", "Ed Wood")),
    ("Are both Cypress and Ajuga genera?", ("Cypress", "Ajuga")),
    ("What occupation was shared by David Yates and Pietro Germi?", ("David Yates", "Pietro Germi")),
])
def test_heuristic_comparison(question: str, entities: tuple[str, str]) -> None:
    plan = HeuristicPlanner().plan(question, state())
    assert plan.strategy is Strategy.PARALLEL and plan.sub_queries == entities


def test_heuristic_bridge_default() -> None:
    q = "What is the name of the fight song of the university whose campus is in Lawrence?"
    plan = HeuristicPlanner().plan(q, state())
    assert plan.strategy is Strategy.CHAINED and plan.sub_queries == (q, "{bridge} " + q)


def test_parse_valid_plans() -> None:
    p = parse_plan('Sure! {"strategy": "parallel", "sub_queries": ["A", "B"], "reason": "r"}', 4, 3)
    assert p.strategy is Strategy.PARALLEL and p.sub_queries == ("A", "B")
    p = parse_plan('{"strategy": "CHAINED", "sub_queries": ["find X", "{bridge} age"]}', 4, 3)
    assert p.strategy is Strategy.CHAINED
    p = parse_plan('{"strategy": "SINGLE", "sub_queries": ["a", "b"]}', 4, 3)
    assert p.sub_queries == ("a",)


@pytest.mark.parametrize("reply, error", [
    ("no json here", "no JSON"),
    ('{"strategy": "PARALLEL", "sub_queries": ["A", "B",]}', "invalid JSON"),
    ('{"strategy": "DIRECT", "sub_queries": ["A"]}', "unknown strategy"),
    ('{"strategy": "SINGLE", "sub_queries": []}', "non-empty list"),
    ('{"strategy": "PARALLEL", "sub_queries": ["A"]}', "PARALLEL needs"),
    ('{"strategy": "PARALLEL", "sub_queries": ["A","B","C","D","E"]}', "PARALLEL needs"),
    ('{"strategy": "CHAINED", "sub_queries": ["find X", "X age"]}', "{bridge}"),
    ('{"strategy": "CHAINED", "sub_queries": ["{bridge}", "{bridge} age"]}', "{bridge}"),
])
def test_parse_rejects_bad_plans(reply: str, error: str) -> None:
    with pytest.raises(PlanError, match=error):
        parse_plan(reply, max_branches=4, max_hops=3)


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()
        return self.reply


def test_llm_planner_falls_back_to_heuristic() -> None:
    s = state()
    plan = LLMPlanner(FakeLLM("I think PARALLEL"), 4, 3).plan(
        "Who died first, George Archainbaud or Ralph Murphy?", s)
    assert plan.strategy is Strategy.PARALLEL
    assert plan.reason.startswith("fallback (no JSON object)") and s.llm_calls == 1
