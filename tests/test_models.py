import pytest

from ai_chatbot.rag.models import BudgetExceeded, RAGState


def test_step_records_trace_even_on_error() -> None:
    state = RAGState(question="q", llm_budget=1)
    with state.step("retrieve", query="q") as detail:
        detail["n_docs"] = 3
    with pytest.raises(ValueError), state.step("boom"):
        raise ValueError
    assert [e.step for e in state.trace] == ["retrieve", "boom"]
    assert state.trace[0].detail == {"query": "q", "n_docs": 3}


def test_llm_budget() -> None:
    state = RAGState(question="q", llm_budget=2)
    state.charge_llm()
    state.charge_llm()
    with pytest.raises(BudgetExceeded):
        state.charge_llm()
    assert state.llm_calls == 2
