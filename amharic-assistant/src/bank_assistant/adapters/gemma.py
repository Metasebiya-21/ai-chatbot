"""A chat model for what the rules and documents do not cover: Gemma 4 with a trained add-on.

The model, its instructions and its own checks are not in this repository. ASSISTANT_GEMMA_DIR names the
folder that holds them, as a package called `brain` with a `chat_v5` module. That module starts
llama.cpp (`llama-server` must be on PATH) on this machine only, so nothing the customer writes leaves it.
It prepares a request, such as a transfer, as rows to show. It cannot send anything to a bank.
"""

from __future__ import annotations

import importlib
import json
import math
import re
import sys
import threading
import urllib.request
from decimal import Decimal
from pathlib import Path

from bank_assistant.models import Account, Card, Talked
from bank_assistant.ports import TalkerUnavailable

CONVERSATIONS_KEPT = 200


class GemmaTalker:
    def __init__(self, folder: Path) -> None:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        self._chat = importlib.import_module("brain.chat_v5")
        self._lock = threading.Lock()  # one model, and its balance is a module setting: one turn at a time
        self._talks: dict[str, object] = {}
        self._server = self._chat.start()

    def talk(self, session_id: str, text: str, accounts: list[Account]) -> Talked:
        # "APP:" is how the bank app itself reports a result, so a customer must not be able to write it.
        text = re.sub(r"^(?:\s*APP\s*:)+\s*", "", text, flags=re.I)
        with self._lock:
            talk = self._talks.pop(session_id, None) or self._chat.Talk()
            self._talks[session_id] = talk  # newest last
            while len(self._talks) > CONVERSATIONS_KEPT:
                self._talks.pop(next(iter(self._talks)))
            self._tell_balance(accounts)
            try:
                said = talk.turn(text)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                self._talks.pop(session_id, None)
                raise TalkerUnavailable from e
        card = said["card"] and Card(said["card"]["service"], tuple((k, v) for k, v in said["card"]["rows"]))
        return Talked(said["text"], card or None, said["why"])

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 200) -> str:
        """The trained model without a conversation or a balance, to word approved advice."""
        said = self._ask(messages, max_tokens, self._chat.STRENGTH)
        return said["message"]["content"].strip()

    def judge(self, prompt: str) -> dict[str, float]:
        """The first word the model would answer, with probabilities. The graders ask plain Gemma, add-on off."""
        said = self._ask([{"role": "user", "content": prompt}], 1, 0, logprobs=True, top_logprobs=20)
        first = said["logprobs"]["content"][0]["top_logprobs"]
        return {t["token"]: math.exp(t["logprob"]) for t in first}

    def _ask(self, messages, max_tokens: int, strength: float, **more) -> dict:
        body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "lora": [{"id": 0, "scale": strength}],
                "chat_template_kwargs": {"enable_thinking": False}, **more}
        request = urllib.request.Request(f"http://127.0.0.1:{self._chat.PORT}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        with self._lock, urllib.request.urlopen(request, timeout=80) as r:
            return json.load(r)["choices"][0]

    def close(self) -> None:
        """Stop the model with the app, or it keeps its memory and its port."""
        self._server.terminate()

    def _tell_balance(self, accounts: list[Account]) -> None:
        """Only the first active account's whole birr, from the bank. No other bank fact is given."""
        first = next((a for a in accounts if a.status == "active" and a.currency == "ETB"), None)
        birr = int(max(first.available, Decimal(0))) if first else 0
        data = f"balance {self._chat.money.words(birr)} ብር" if first else "none"
        self._chat.BALANCE = birr
        self._chat.SYSTEM = self._chat.system(self._chat.SERVICES, data)
