"""Wire the parts together. To swap a part, build the Assistant with another adapter here."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from bank_assistant import replies
from bank_assistant.assistant import Assistant
from bank_assistant.models import Document, Option
from bank_assistant.banks import Banks
from bank_assistant.names import Names
from bank_assistant.ports import Adviser, AuditLog, BankAccounts, DocumentGrader, Expert, Reader, Retriever, Talker
from bank_assistant.router import LinearRouter
from bank_assistant.search import Bm25Retriever, PassageWriter, load_documents


def build_assistant(data: Path, bank: BankAccounts, audit: AuditLog, retriever: Retriever | None = None,
                    talker: Talker | None = None, adviser: Adviser | None = None,
                    documents_file: Path | None = None, reader: Reader | None = None,
                    grader: Callable[[list[Document]], DocumentGrader] | None = None, names: Names | None = None,
                    banks: Banks | None = None, expert: Callable[[list[Document], Names | None], Expert] | None = None) -> Assistant:
    documents_file = documents_file or data / "documents.json"
    documents = load_documents(documents_file)
    assistant = Assistant(LinearRouter.load(data / "router.json"), retriever or Bm25Retriever(documents),
                          PassageWriter(), bank, audit, talker, adviser, grader(documents) if grader else None, reader)
    more = json.loads(documents_file.read_text(encoding="utf-8"))
    lost_card = more.get("lost_card", "lost-card")
    assistant.lost_card = next((d for d in documents if d.doc_id == lost_card), None)
    assistant.banks = banks
    assistant.documents = documents
    assistant.expert = expert(documents, names) if expert else None
    if names:
        assistant.names, assistant.who = names, replies.who(names.bank, names.app)
        assistant.about_product = tuple(d for d in documents if d.access == "public" and names.about_product(f"{d.title} {d.text}"))
    if "start" in more:  # requests to tap that this document set can answer
        assistant.start = (replies.SHOW_BALANCE, *(Option(t, t) for t in more["start"]))
    return assistant
