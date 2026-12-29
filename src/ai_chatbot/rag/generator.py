"""Generator adapter for any OpenAI-compatible chat endpoint (a local Gemma, vLLM, ...)."""

from __future__ import annotations

from openai import OpenAI

from ai_chatbot.rag.models import RAGState


class OpenAIGenerator:
    """temperature=0 so evaluation runs are repeatable."""

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature

    def generate(self, system: str, user: str, state: RAGState) -> str:
        state.charge_llm()  # before the request: a refused call must not reach the model
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            # Gemma otherwise thinks aloud first, and its server rejects the reply.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return (response.choices[0].message.content or "").strip()
