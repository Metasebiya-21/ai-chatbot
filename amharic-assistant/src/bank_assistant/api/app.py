"""HTTP API and the demo screen.

    uv run uvicorn bank_assistant.api.app:app --port 8000

Set ASSISTANT_SCRIBE_DIR to Addis Scribe (or ASSISTANT_HOHE_DIR to Hohe) to turn the microphone on, and ASSISTANT_VOICE_DIR
with ASSISTANT_VOICE_BASE_DIR to downloaded Chatterbox models to read replies aloud.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from bank_assistant.adapters.audit import JsonlAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.assistant import MAX_CHARS, Assistant
from bank_assistant.build import build_assistant
from bank_assistant.models import Session, Transcript
from bank_assistant.banks import Banks
from bank_assistant.names import Names
from bank_assistant.packs import Pack
from bank_assistant import clips, gemination, replies, spoken, turns
from bank_assistant.ports import SpeechToText, TextToSpeech
from bank_assistant.wire import to_json

ROOT = Path(__file__).resolve().parents[3]
WEB = Path(__file__).resolve().parents[1] / "web"
SESSION_SECONDS = 15 * 60
REPLIES_KEPT = 20  # replies per session that can still be read out
SHARED_AUDIO_KEPT = 200
MAX_WAV_BYTES = 2_000_000  # about a minute of 16 kHz mono speech


class Sessions:
    """In memory, so a restart ends every conversation. Several servers would need a shared store."""

    def __init__(self) -> None:
        self._open: dict[str, Session] = {}
        self._lock = threading.Lock()

    def start(self, customer_id: str) -> Session:
        session = Session(secrets.token_urlsafe(24), customer_id)
        with self._lock:
            now = time.monotonic()
            self._open = {k: s for k, s in self._open.items() if now - s.seen_at < SESSION_SECONDS}
            self._open[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            session = self._open.get(session_id)
            if session is None or time.monotonic() - session.seen_at >= SESSION_SECONDS:
                self._open.pop(session_id, None)
                raise HTTPException(401, "session ended")
            session.seen_at = time.monotonic()
            return session


class StartRequest(BaseModel):
    customer_id: str


class AskRequest(BaseModel):
    session_id: str
    text: str = Field(max_length=MAX_CHARS * 4)  # the assistant explains its own, shorter limit
    # Grader A on the testers' switches. Left out: as the server was started.
    grade_documents: bool | None = None
    grade_advice: bool | None = None
    check_answer: bool | None = None  # "answer or say not found"


def _speech_from_env() -> SpeechToText | None:
    if folder := os.getenv("ASSISTANT_HOHE_DIR"):
        from bank_assistant.adapters.hohe import HoheSpeech
        return HoheSpeech(Path(folder))
    if folder := os.getenv("ASSISTANT_SCRIBE_DIR"):
        from bank_assistant.adapters.scribe import ScribeSpeech
        return ScribeSpeech(Path(folder))
    return None


def _voice_from_env(speech) -> TextToSpeech | None:
    model, base, sample = (os.getenv(f"ASSISTANT_VOICE_{k}") for k in ("DIR", "BASE_DIR", "SAMPLE"))
    if not (model and base):
        return None
    from bank_assistant.adapters.chatterbox import ChatterboxVoice
    doubled = gemination.load(ROOT / "data" / "gemination.json")
    aligner = speech if hasattr(speech, "letter_times") else None  # only Hohe says when each letter is heard
    voice = ChatterboxVoice(Path(model), Path(base), Path(sample) if sample else None, aligner, doubled)
    if sample:  # the clips are of another speaker
        return voice
    folders = [ROOT / "data" / "clips", *([Path(more)] if (more := os.getenv("ASSISTANT_CLIPS")) else [])]
    return clips.ClipVoice(voice, folders, doubled, clips.voice_id(Path(model)))


class Late:
    """The voice or the microphone while run.sh still installs it: the chat starts without it, and it turns on by itself."""

    name = ""

    def __init__(self, ready: Path, status: Path | None, load: Callable[[], Any]) -> None:
        self._ready, self._status, self._load = ready, status, load
        self._model: Any = None
        self._failed = False
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self) -> None:
        while not self._ready.exists():
            time.sleep(3)
        importlib.invalidate_caches()  # the packages were installed after this program started
        try:
            self._model = self._load()
        except Exception as e:  # the chat must go on
            self._failed = True
            print(f"The {self.name} could not be loaded: {e!r}. Restart with bash run.sh.", flush=True)

    @property
    def waiting(self) -> str:
        """What the screen says until it is on. Then empty."""
        if self._model:
            return ""
        if self._failed:
            return f"The {self.name} could not be loaded. Restart with bash run.sh."
        if self._ready.exists():
            return f"The {self.name} is loading."
        try:
            done = self._status.read_text(encoding="utf-8").strip() if self._status else ""
        except OSError:
            done = ""
        if done == "stopped":
            return f"The {self.name} could not be installed. The chat still works. Run bash run.sh again later."
        return f"The {self.name} is still installing{f' ({done})' if done else ''}. You can use the chat; it turns on by itself."

    def _now(self) -> Any:
        if not self._model:
            raise HTTPException(503, self.waiting)
        return self._model


class LateVoice(Late):
    name = "voice"

    def speak(self, text: str) -> bytes:
        return self._now().speak(text)


class LateSpeech(Late):
    name = "microphone"

    def transcribe(self, wav: bytes) -> Transcript:
        return self._now().transcribe(wav)


def _late(kind: type[Late], name: str, load: Callable[[], Any]) -> Any:
    """What run.sh is still installing, or what is already here."""
    if not (ready := os.getenv(f"ASSISTANT_{name}_READY")):
        return load()
    status = os.getenv(f"ASSISTANT_{name}_STATUS")
    return kind(Path(ready), Path(status) if status else None, load)


def _talker_from_env():
    if not (folder := os.getenv("ASSISTANT_GEMMA_DIR")):
        return None
    from bank_assistant.adapters.gemma import GemmaTalker
    return GemmaTalker(Path(folder), _switched_on("ASSISTANT_CHAT_SEARCH", "on"))


def _advice_modules(talker):
    """Python files that use the running chat model: the advice, with make(complete, judge) or make(complete, judge, entail),
    and the grader for documents, with Advice(complete, judge, entries). The second is documents_grader.py beside the
    first if it exists, because advice and documents can need different graders."""
    if not (talker and (file := os.getenv("ASSISTANT_ADVICE_FILE"))):
        return None, None
    advice, other = _python_file(Path(file)), Path(file).with_name("documents_grader.py")
    return advice, _python_file(other) if other.exists() else advice


def _python_file(file: Path):
    spec = importlib.util.spec_from_file_location(f"assistant_{file.stem}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _switched_on(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("on", "1", "true", "yes")


def create_app(assistant: Assistant, bank: DemoBank, speech: SpeechToText | None,
               voice: TextToSpeech | None = None, on_stop: Callable[[], None] | None = None,
               grader_a: dict[str, bool] | None = None, check_answer: bool | None = None, warm_up: list[Callable[[], None]] | None = None, title: str = "") -> FastAPI:
    """warm_up: what the chat model reads once at the start. Fixed replies work meanwhile, and "ready" says when it is done.
    grader_a: how grader A starts, for each of "documents" and "advice" that has one. It becomes switches on the screen.
    check_answer: how "answer or say not found" starts, or None when there is no such check."""

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        threading.Thread(target=warm, daemon=True).start()
        yield
        if on_stop:
            on_stop()

    warmed = threading.Event()
    if not warm_up:
        warmed.set()

    def warm() -> None:
        for step in warm_up or ():
            with contextlib.suppress(Exception):  # the first question then pays for it instead
                step()
        warmed.set()

    app, sessions = FastAPI(title="Amharic bank assistant", lifespan=lifespan), Sessions()
    shared_audio: dict[str, bytes] = {}  # never holds a balance

    @app.get("/", include_in_schema=False)
    def screen() -> FileResponse:
        return FileResponse(WEB / "index.html")

    @app.get("/api/demo")
    def demo() -> dict[str, Any]:
        notes = {part: getattr(part, "waiting", "") for part in (speech, voice) if part is not None}  # what is still installing
        if not warmed.is_set():
            notes["model"] = "The chat model is still starting, so the first answers can be slow."
        return {"title": title, "customers": bank.customers(), "ready": warmed.is_set(), "speech": notes.get(speech) == "", "voice": notes.get(voice) == "",
                "late_note": " ".join(n for n in notes.values() if n),
                "own_documents": assistant.start is not replies.START, "start": [o.say for o in assistant.start], "grader_a": grader_a or {}, "check_answer": check_answer}

    # DEMO ONLY: picking a customer stands in for the bank app's login. In the real app the
    # customer id must come from the login token, or anyone could read anyone's balance.
    @app.post("/api/session")
    def start(body: StartRequest) -> dict[str, str]:
        if body.customer_id not in {c["id"] for c in bank.customers()}:
            raise HTTPException(404, "unknown demo customer")
        session = sessions.start(body.customer_id)
        threading.Thread(target=lambda: warmed.wait() and assistant.prepare(session), daemon=True).start()
        return {"session_id": session.session_id}

    @app.post("/api/ask")
    def ask(body: AskRequest) -> dict[str, Any]:
        session = sessions.get(body.session_id)
        session.grade_documents, session.grade_advice = body.grade_documents, body.grade_advice
        session.check_answer = body.check_answer
        with turns.answering():
            reply = assistant.handle(session, body.text)
        reply_id = secrets.token_urlsafe(8)
        session.spoken[reply_id] = (spoken.reply(reply), bool(reply.accounts) or session.figures)
        while len(session.spoken) > REPLIES_KEPT:
            session.spoken.pop(next(iter(session.spoken)))
        return {**to_json(reply), "reply_id": reply_id}

    # Takes a reply's id, not text, so nobody can make the bank's voice say something else.
    @app.get("/api/speak")
    async def speak(request: Request, session_id: str, reply_id: str) -> Response:
        found = sessions.get(session_id).spoken.get(reply_id)
        if found is None:
            raise HTTPException(404, "no such reply")
        if voice is None:
            raise HTTPException(503, "no voice model is loaded")
        said, private = found
        if (wav := shared_audio.get(said)) is None:
            wav = await _speak(voice, said, request.is_disconnected)
        if wav is None:
            return Response(status_code=499)  # stopped, or a new question was asked, so nobody waits for it
        if not private and len(shared_audio) < SHARED_AUDIO_KEPT:
            shared_audio[said] = wav  # the same answer for every customer, so make it once
        return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/transcribe")
    async def transcribe(request: Request, session_id: str) -> dict[str, Any]:
        """Speech to text only: the customer sees what was heard, and the screen then asks it."""
        sessions.get(session_id)
        if speech is None:
            raise HTTPException(503, "no speech model is loaded")
        wav = bytearray()
        async for chunk in request.stream():
            wav += chunk
            if len(wav) > MAX_WAV_BYTES:
                raise HTTPException(413, "recording too long")
        try:
            with turns.answering():
                heard = await run_in_threadpool(speech.transcribe, bytes(wav))  # the audio is never stored
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, "could not read the recording") from e
        return {"text": heard.text, "confidence": heard.confidence}

    return app


async def _speak(voice: TextToSpeech, said: str, gone: Callable[[], Any]) -> bytes | None:
    """The speech, or None once the listener has gone: it must not keep the processor busy for nobody."""
    speech, start = turns.Speech(), time.monotonic()

    def make() -> bytes | None:
        with turns.speaking(speech), contextlib.suppress(turns.Stopped):
            return voice.speak(said)

    making = asyncio.ensure_future(run_in_threadpool(make))
    while not (await asyncio.wait({making}, timeout=0.5))[0]:
        if await gone():
            speech.stop.set()
    if (took := time.monotonic() - start) > 2:
        print(f"Voice: {took:.0f} s, of which {speech.waited:.0f} s waiting for answers{', stopped' if speech.stop.is_set() else ''}", flush=True)
    return making.result()


def _nli_from_env():
    """Grader B's own small model. Without it the chat model does this check."""
    if not (folder := os.getenv("ASSISTANT_NLI_DIR")):
        return None
    from bank_assistant.adapters.nli import NliChecker
    return NliChecker(Path(folder), by_sentence=_switched_on("ASSISTANT_NLI_BY_SENTENCE", "on"))


def _shop_app(pack: Pack) -> FastAPI:
    """A shop of its own. Nothing of a bank is loaded: no accounts, no bank pages, no advice about money."""
    from bank_assistant.adapters.demo_shop import DemoShop
    from bank_assistant.adapters.shopper import Shopper
    from bank_assistant.search import load_documents
    from bank_assistant.shop_only import ShopAssistant, ShopTeller, shop_mind
    from bank_assistant.shopping import Shopping
    from bank_assistant.store_door import StoreDoor
    if not (talker := _talker_from_env()) or talker.slots < 2:
        raise RuntimeError("A shop of its own needs the chat model (ASSISTANT_GEMMA_DIR) and llama-server with -np 2.")
    how = float(os.getenv("ASSISTANT_MIND_STRENGTH", "0")), int(os.getenv("ASSISTANT_MIND_ADDON", "0"))
    goods, mind, teller = DemoShop(pack.files["shop"]), shop_mind(talker, load_documents(pack.files["pages"]), pack.name, *how), ShopTeller(talker, *how)
    shopping = Shopping(StoreDoor(goods, goods.placed, goods.contact), Shopper(talker, *how, alone=True), talker, None)
    audit = JsonlAudit(Path(os.getenv("ASSISTANT_AUDIT_FILE", ROOT / "logs" / "audit.jsonl")))
    speech = _late(LateSpeech, "SPEECH", _speech_from_env)
    voice = _late(LateVoice, "VOICE", partial(_voice_from_env, speech))
    assistant = ShopAssistant(mind, talker, teller, shopping, audit, pack.name, pack.start)
    return create_app(assistant, goods, speech, voice, talker.close, warm_up=[m.warm_up for m in (mind, teller, shopping)], title=pack.name)


def _default_app() -> FastAPI:
    data = ROOT / "data"
    if folder := os.getenv("ASSISTANT_PACK"):
        pack = Pack.load(Path(folder))
        if pack.shop_only:
            return _shop_app(pack)
        os.environ.update(pack.settings())
    bank = DemoBank(data / "demo_bank.json")
    audit = JsonlAudit(Path(os.getenv("ASSISTANT_AUDIT_FILE", ROOT / "logs" / "audit.jsonl")))
    speech = _late(LateSpeech, "SPEECH", _speech_from_env)
    # Before the chat model: the voice needs twice its memory for a moment while it loads.
    voice = _late(LateVoice, "VOICE", partial(_voice_from_env, speech))
    talker = _talker_from_env()
    documents = os.getenv("ASSISTANT_DOCUMENTS")
    adviser = grader = switches = checks = None
    advice, documents_grader = _advice_modules(talker)
    if advice:
        from bank_assistant.adapters.gemma import GradedDocuments, SwitchedAdvice
        grader_a, grader_b = _switched_on("ASSISTANT_GRADER_A", "off"), _switched_on("ASSISTANT_GRADER_B", "on")
        adviser = SwitchedAdvice.made_by(advice.make, talker.complete, talker.judge, grader_a, grader_b, _nli_from_env())
        switches = {"advice": grader_a}
        if documents:  # the made-up documents are few, and the word search was tuned on them
            checks = _switched_on("ASSISTANT_CHECK_ANSWER", "off")
            grader = partial(GradedDocuments, partial(documents_grader.Advice, talker.complete, talker.judge), grades=grader_a,
                             judge=talker.judge, complete=talker.complete, checks_answer=checks)
            switches = {"documents": grader_a, **switches}
    expert = None
    if talker and documents and _switched_on("ASSISTANT_EXPERT", "on") and not _switched_on("ASSISTANT_UNDERSTAND", "off"):
        if talker.slots > 1:
            from bank_assistant.adapters.oracle import Oracle
            expert = partial(Oracle, talker)
        else:
            print("The expert on the documents is off: start llama-server with -np 2 and a longer -c (see run.sh).", flush=True)
    assistant = build_assistant(data, bank, audit, talker=talker, reader=talker, adviser=adviser, grader=grader,
                                documents_file=Path(documents) if documents else None,
                                names=Names.load(Path(names)) if (names := os.getenv("ASSISTANT_NAMES")) else None,
                                banks=Banks.load(Path(banks)) if (banks := os.getenv("ASSISTANT_BANKS")) else None, expert=expert)
    if talker and documents and talker.slots > 1 and _switched_on("ASSISTANT_UNDERSTAND", "off") and (prompt := os.getenv("ASSISTANT_MIND_PROMPT")):
        # The model understands first (understand.py). Without this switch everything stays as it was.
        from bank_assistant.adapters.mind import Mind
        from bank_assistant.adapters.teller import Teller
        from bank_assistant.understand import Understanding
        mind = Mind(talker, assistant.documents, assistant.names, Path(prompt).read_text(encoding="utf-8"), strength := float(os.getenv("ASSISTANT_MIND_STRENGTH", "0")), addon := int(os.getenv("ASSISTANT_MIND_ADDON", "0")))
        shopping, more = None, ()
        if _switched_on("ASSISTANT_SHOP", "off"):
            from bank_assistant.adapters import shopper
            from bank_assistant.adapters.demo_shop import DemoShop
            from bank_assistant.shopping import Shopping
            from bank_assistant.store_door import StoreDoor
            goods = DemoShop(Path(os.getenv("ASSISTANT_SHOP_FILE", data / "demo_shop.json")))
            shopping = Shopping(StoreDoor(goods, goods.placed, goods.contact), shopper.Shopper(talker, strength, addon), talker, bank)
            more = ((shopper.AIM, shopper.MEANS, shopper.EXAMPLES, shopper.INSTEAD),)
        teller = Teller(talker, strength, addon, more)
        assistant = Understanding(mind, talker, assistant, teller, shopping)
        return create_app(assistant, bank, speech, voice, talker.close, switches, checks, [m.warm_up for m in (mind, teller, shopping, adviser) if m])
    return create_app(assistant, bank, speech, voice, talker.close if talker else None,
                      switches, checks, [m.warm_up for m in (talker, assistant.expert, assistant.grader, adviser) if m])


app = _default_app()
