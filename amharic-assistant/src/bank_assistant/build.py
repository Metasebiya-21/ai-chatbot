"""Wire the parts together. To swap a part, build the Assistant with another adapter here."""

from __future__ import annotations

from pathlib import Path

from bank_assistant.assistant import Assistant
from bank_assistant.ports import Adviser, AuditLog, BankAccounts, Retriever, Talker
from bank_assistant.router import LinearRouter
from bank_assistant.search import Bm25Retriever, PassageWriter, load_documents


def build_assistant(data: Path, bank: BankAccounts, audit: AuditLog, retriever: Retriever | None = None,
                    talker: Talker | None = None, adviser: Adviser | None = None) -> Assistant:
    documents = load_documents(data / "documents.json")
    assistant = Assistant(LinearRouter.load(data / "router.json"), retriever or Bm25Retriever(documents),
                          PassageWriter(), bank, audit, talker, adviser)
    assistant.lost_card = next((d for d in documents if d.doc_id == "lost-card"), None)
    return assistant
