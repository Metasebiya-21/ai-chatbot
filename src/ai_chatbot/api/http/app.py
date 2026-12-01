"""FastAPI app: the HTTP adapter around the orchestrator. The RAG core never imports this.

    uv run uvicorn ai_chatbot.api.http.app:app

Models load once at startup (the lifespan), not per request.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ai_chatbot.api.http.routers.ask import router
from ai_chatbot.config import settings
from ai_chatbot.systems import SYSTEMS


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.orchestrator = SYSTEMS[settings.api_system](settings.top_k)
    yield


app = FastAPI(title="Composite RAG", lifespan=lifespan)
app.include_router(router)
