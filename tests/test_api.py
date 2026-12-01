"""HTTP layer with a fake orchestrator: no models, no LLM. TestClient without `with` skips the
lifespan, so the real system is never built."""

from pathlib import Path

import httpx
import openai
from fastapi.testclient import TestClient

from ai_chatbot.api.http.app import app
from ai_chatbot.api.http.routers.ask import get_orchestrator
from ai_chatbot.rag.models import Branch, Doc, Grade, GradedDoc, Plan, RAGState, Strategy

TEMPLE = Doc(1, "Shirley Temple", "Shirley Temple was Chief of Protocol.",
             ("Shirley Temple was Chief of Protocol.",))


class FakeOrchestrator:
    def run(self, question: str) -> RAGState:
        state = RAGState(question, llm_budget=5)
        state.plan = Plan(Strategy.CHAINED, (question, "{bridge} job"))
        g = GradedDoc(TEMPLE, Grade.CORRECT, 0.9, TEMPLE.sentences)
        # The same doc in two branches must appear once, with its best relevance.
        state.branches = [Branch("a", docs=[g]), Branch("b", hop=1, docs=[g])]
        with state.step("generate"):
            state.answer = "Chief of Protocol"
        state.llm_calls = 3
        return state


class DownOrchestrator:
    def run(self, question: str) -> RAGState:
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))


def client(orchestrator: object) -> TestClient:
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    return TestClient(app)


def test_ask_returns_answer_sources_and_trace() -> None:
    r = client(FakeOrchestrator()).post("/ask", json={"question": "  What job?  "})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == "What job?" and body["answer"] == "Chief of Protocol"
    assert body["strategy"] == "chained" and body["groundedness"] is None
    assert [s["title"] for s in body["sources"]] == ["Shirley Temple"]
    assert body["trace"][0]["step"] == "generate" and body["llm_calls"] == 3


def test_ask_rejects_empty_and_huge_questions() -> None:
    c = client(FakeOrchestrator())
    assert c.post("/ask", json={"question": ""}).status_code == 422
    assert c.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_ask_maps_llm_outage_to_503() -> None:
    assert client(DownOrchestrator()).post("/ask", json={"question": "Who?"}).status_code == 503


def test_rag_core_does_not_import_fastapi() -> None:
    rag = Path(__file__).parents[1] / "src" / "ai_chatbot" / "rag"
    assert not [p for p in rag.glob("*.py") if "fastapi" in p.read_text()]
