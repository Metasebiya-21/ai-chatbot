# CLAUDE.md

Guidance for Claude Code in this repository. For the models and the design of the Amharic assistant see
[ARCHITECTURE.md](ARCHITECTURE.md). The repository holds two separate Python projects that share no code.

| Project | Where | What it is |
|---|---|---|
| Composite RAG | root: `src/ai_chatbot`, `scripts`, `tests` | English multi-hop question answering on HotpotQA. **Reference only: do not change it unless asked** |
| Amharic bank assistant | `amharic-assistant/` | Proof of concept: bank questions and balances in Amharic, typed or spoken. Current work happens here |

Each has its own `pyproject.toml`, environment and tests. Run commands from the project's own folder.

## Rules

- **Leave `main` alone.** Work on the prototype branch.
- **This repository is public.** Commit no real customer data, bank names, internal documents or keys. All bank
  data here is made up; keep it that way.
- **Amharic is the default language** of everything a customer sees or hears. The notes around the demo, the code
  and the docs are in English.
- Amharic text written by Claude has not been checked by a native speaker. Say so when you add or change any.
- Real customer data must stay in Ethiopia: never add a call that sends customer text or audio to an outside service.

## Amharic bank assistant

```bash
cd amharic-assistant
uv venv && uv pip install -e ".[dev]"
uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000   # http://localhost:8000
uv run --no-sync pytest                                           # about 2 seconds, no models needed
uv run --no-sync pytest tests/test_assistant.py -k balance        # a few tests
```

`bash run.sh` runs it with Gemma, the Addis Scribe microphone and the Chatterbox voice (both always on) on the CPU (Mac or Linux; [MAC.md](amharic-assistant/MAC.md)). It needs the private pack, which
it unpacks into `amharic-assistant/private/`. Git ignores that folder; never commit it. Gemma is the only language
model here, version 7 by default: a small add-on of the same model file that version 6 uses. `ASSISTANT_GEMMA=6 bash run.sh` goes back
to version 6, and only one is loaded. llama.cpp is just the program that runs it.

Without models it runs as a typed chat. Model downloads and pinned versions for speech and reading aloud are in
`amharic-assistant/README.md`.

### How it runs

At start, `api/app.py` loads `data/documents.json`, `data/router.json` and `data/demo_bank.json`, wires the
`Assistant` in `build.py`, and loads the speech and voice models only if their variables are set. Everything else is
standard-library Python, so the typed chat starts in a moment.

One turn in the browser:

1. The screen (`web/index.html`) calls `GET /api/demo` for the made-up customers and which models are loaded, then
   `POST /api/session` with the chosen customer. This stands in for the bank app's login.
2. **Typed:** the text goes to `POST /api/ask`. **Spoken:** one tap records until 1.5 seconds of quiet (30 seconds at
   most), the page converts it to 16 kHz mono WAV, `POST /api/transcribe` returns the text, and the page then sends
   that text to `/api/ask` like typed text. Audio is never stored.
3. `Assistant.handle` returns a `Reply`; `wire.py` turns it into JSON with the text, accounts, source, options to tap
   and the trace that the screen shows under "How it decided".
4. **Read aloud:** on by default; the browser keeps the choice. A tap on the button while the speech is made does nothing, only `ሰርዝ` cancels. `GET /api/speak` takes the reply's id, never text, so nobody can make the voice say something else.
   Audio without a balance is cached for all customers; audio with a balance never is.

Sessions live in memory, end after 15 minutes without a message, and keep the last 20 replies for reading aloud.

| Variable | Effect |
|---|---|
| `ASSISTANT_SCRIBE_DIR` | Addis Scribe speech-to-text files (what `run.sh` uses). Needs the `listen` extra |
| `ASSISTANT_HOHE_DIR` | Hohe speech-to-text model folder. Wins over Addis Scribe if both are set |
| `ASSISTANT_SPEECH_READY`, `ASSISTANT_VOICE_READY` (and `..._STATUS`) | Set by `run.sh` while `scripts/get_voice.py` still installs them: each turns on when its file appears |
| `ASSISTANT_VOICE_DIR`, `ASSISTANT_VOICE_BASE_DIR` | Chatterbox Amharic adapter and its base model; both are needed |
| `ASSISTANT_VOICE_SAMPLE` | WAV of the speaker to imitate, recorded with their consent. Default: the sample shipped with the model |
| `ASSISTANT_CLIPS` | Folder with a bank's own answers as ready speech, beside the fixed replies in `data/clips`. Not used with `ASSISTANT_VOICE_SAMPLE`, which is another voice |
| `ASSISTANT_GEMMA_DIR` | Folder holding the chat model's `brain` package. Needs `llama-server` on PATH. The model is private: never commit it, its instructions or its test questions |
| `ASSISTANT_ADVICE_FILE` | Python file with the advice entries and the two graders: `make(complete, judge)`, or `make(complete, judge, entail)` to use the NLI model itself. `documents_grader.py` beside it, with `Advice(complete, judge, entries)`, searches and grades the documents; without it the advice file does. Only used together with the chat model |
| `ASSISTANT_GRADER_A`, `ASSISTANT_GRADER_B` | `on` or `off`. **By default A is off and B is on** (decided for the demo). Keep the code of both. Testers can switch A on the screen, separately for bank answers and advice; the choice goes with each `/api/ask` as `grade_documents` and `grade_advice` |
| `ASSISTANT_CHAT_SEARCH` | `on` (default) or `off`. Whether a question about the chat also gets the 5 closest earlier messages of that same chat, or only the facts and the last 5 messages |
| `ASSISTANT_EXPERT` | `on` (default) or `off`. The expert (`adapters/oracle.py`): plain Gemma has all documents in its instructions and explains them in its own words. Needs `ASSISTANT_DOCUMENTS` and a llama-server with two slots, as `run.sh` starts it (`-c 20480 -np 2 --kv-unified`) |
| `ASSISTANT_NLI_DIR` | Folder with `model.onnx` and `tokenizer.json` of an NLI model. It then does grader B's check instead of the chat model, sentence by sentence (`ASSISTANT_NLI_BY_SENTENCE`, `on` by default). Needs the `check` extra and 1.1 GB of memory. `run.sh` uses `private/nli` if it is there |
| `ASSISTANT_CHECK_ANSWER` | `on` or `off` (default). "Answer or say not found": before a document is quoted, plain Gemma gets only its text and either answers or says that the answer is not there. Then the customer is told so, or, if the message is a worry about money and no question about the bank, gets the approved advice. Gemma's wording is never shown. Testers can switch it on the screen (`check_answer`) |
| `ASSISTANT_DOCUMENTS` | JSON file to use instead of `data/documents.json`. Keep a bank's own documents outside this repository |
| `ASSISTANT_NAMES` | JSON file with what the bank and its app are called and how people say it (`names.py`). They become "this bank" and "the app" in a message, and the assistant says them when asked who it is. It can also name another product of the bank, such as a wallet: questions about that are only answered from documents that name it. `run.sh` uses `private/names.json`. Real names stay out of this repository |
| `ASSISTANT_BANKS` | JSON file with the other banks, how people say their names, and how many digits their account numbers usually have (`banks.py`). An empty `digits` means not certain, and then the length is not checked. `run.sh` uses `private/banks.json` |
| `ASSISTANT_GUARDRAILS`, `ASSISTANT_MISUSE_FILE`, `ASSISTANT_MISUSE_KEY` | With `ASSISTANT_UNDERSTAND=on` only: the bank's guardrail pages (private JSON, shape in `guard.py`) and where repeated misuse is counted (`flags.py`, default `logs/misuse.db`), under a code made with the secret key (default `private/misuse.key`). Not set: nothing is noticed or counted |
| `ASSISTANT_AUDIT_FILE` | Audit log path. Default: `logs/audit.jsonl`. Lines are deleted after 30 days, after 7 if they hold words |
| `ASSISTANT_AUDIT_WORDS` | `on` or `off` (default). The log holds what was decided and how long it took, and no words, names or sums. `on` adds the masked words: only for tests with made-up customers |
| `ASSISTANT_UNDERSTAND` | `on` or `off` (default). The model understands each message first (`understand.py`, `adapters/mind.py`, `notes.py`) and the rules below do not run. Needs `ASSISTANT_MIND_PROMPT` (the private instructions), `ASSISTANT_MIND_STRENGTH` and `ASSISTANT_MIND_ADDON` (which add-on, counted from 0) |

### How it decides

`Assistant._reply` in `assistant.py` owns the order. There is no LLM unless `ASSISTANT_GEMMA_DIR` is set.

```
text -> guard -> tapped option? -> router -> balance path  -> bank API  -> fixed Amharic sentence
                                          -> "not yet" for transfer, card, bill, spending
                                          -> question path -> documents -> the document's own words
```

1. **Guard:** stops empty text, text over 500 characters, and a PIN or password in the chat, in digits or in words. A scam story
   (`scams.py`: someone met online, or a stranger, wants money for customs, a prize, a visa or a job, or somebody asks for their code or PIN) gets a fixed warning.
2. **Tapped option:** if the text is the title of a document just offered, answer from that document.
3. **Router** (`router.py`): TF-IDF over stemmed words, word pairs and 2 to 4 letter groups, with logistic regression
   weights in `data/router.json`. Nine routes: `balance`, `question`, `transfer`, `card`, `spending`, `bill`, `human`,
   `greeting`, `other`. A worry about money (`WORRY`: "my uncle asks me to lend him money") is no request. A short message naming an account right after a balance ("የቁጠባውስ?") stays on the balance path.
4. **Balance path** (`balances.py`): refuses another person's account, works out which kind of account is meant, and
   reads it from the bank. It replies with fixed sentences and says so when the bank's system is down.
5. **Question path** (`search.py`): BM25 over stems and three-letter groups, on `public` documents only. The top
   document is quoted if it scores well and clearly beats the second. Otherwise the closest titles are offered to tap,
   or the assistant says it found no answer. An unsure route also comes here, because reading a document is harmless.
6. **Handoff:** after two requests in a row that it could not answer, it says that this demo has no staff to connect to.
7. **Audit:** one JSON line per message, with every step and its time.

With a chat model (`adapters/gemma.py`), three things happen before the router:

1. **Memory** (`_meant`, `resolve`): a short follow-up is rewritten with what it refers to ("ክፍያውስ?" after an overdraft
   question becomes a question about the overdraft fee), then routed like any other message. A rewrite that brings in a
   new word is thrown away. A question about the chat itself ("do you remember my name?") goes to `recall` (`memory.py`). It is
   answered from a list of facts (`facts.py`) that the model updates in the background after a reply, so that a new value
   replaces the old one, plus the last 5 customer messages and the 5 closest earlier ones of the same chat by word search.
   A question about the customer's own life (`OWN_LIFE`, "what is my mother's name?") goes there at once, and gets "you
   have not told me" if nobody said it. An answer with a number that nobody said is dropped. In ordinary replies the model sees about five turns and a note.
   Refused turns (PINs), balances and account numbers are never remembered. Memory lasts for one session.
   A sentence that may only tell something (`memory.may_tell`) is sorted by the model (`kind`): a fact gets a short
   "noted", a money worry goes to the advice before any document, and anything else goes on as usual. It must be quite
   sure (0.8) of a fact, because a worry that only gets "noted" is worse than a fact that gets advice.
2. **Open task** (`flows.py`, `_continue_task`): transfers and bills are a small state graph. The task holds the details
   so far and the question just asked. The model only reads details out of the words (`read`); the code picks the next
   step and writes every question. Where the money goes never changes on a guess: two banks in one message, a phone number
   where an account number was asked, or an unclear number are asked about again (`Reading.unclear`). An account number said in words can come in any grouping (`said_number` in `amharic.py`): if it can be read in two ways the assistant asks again, and it never fills in a missing digit. The question just asked and the word "birr" decide whether a number is an account or money. **No number is refused for its length or its first digits** (decided). A number put together from words is read back (`check`) before the card, and so is one that is longer or shorter than that bank's usually are (`banks.py`); a yes is enough to go on. A misheard word never replaces the recipient. Another question half way is answered and the task waits. Another transfer half way starts anew and says so. Nothing can be sent.
   After a cancel, a bare "yes" or "send" gets a fixed reply (`_nothing_open`), and a new transfer order wins over an open airtime
   request (`NEW_ORDER`). The model never sees these, because it brought the old request back.
3. **About** (`about_service`): a question about the bank gets a document, titles to tap or "no answer", never the
   model's own knowledge or general advice.

**The expert** (`adapters/oracle.py`, `_explain`): broad questions, "tell me about ...", questions about the bank, and short messages
after an explanation (`_goes_on`) go to plain Gemma, which has every public document and the last 8 messages in front of it.
A question that one page clearly answers (`_one_page`: both searches agree and the page holds the answer) gets that page instead, with all its steps and limits.
It names the pages it used. When an explanation leaves out a number of its one page, a fixed sentence points to that page. A reply is shown only if every number in it is in those pages and grader B's question says that nothing was
added; otherwise the page itself is quoted, or titles are offered. An exact title is still quoted at once, and "I am not sure" is the last
resort. The documents (about 10,000 tokens for 108 pages) stay in llama-server's slot 1, which nothing else may use: call the model through
`complete(..., slot=0)`. They are read once, about 2 minutes on 4 CPU cores, and kept in `private/kept/` for the next start.
The slot is loaded from that copy again (0.1 s) whenever another chat takes over: after a long chat llama-server has written over the end of the documents for some layers, and the next chat waited 80 seconds or more. A changed
document or instruction means reading them again. A reply takes about 8 to 20 seconds without a GPU, nearly all of it writing.

`_with_talker` runs after the rules. The model only replies to greetings, other services such as airtime, and messages the
rules could not place. Balances, quoted documents, refusals, lost cards, spending and
any question that a document is near stay with the rules, because the model made up a bank service when asked about one.
It can fill in a request as a `Card` to look at; nothing can send it. If its words say that something was sent, paid or blocked (`CARRIED_OUT`), the fixed `NOTHING_SENT` is shown instead.

With `ASSISTANT_ADVICE_FILE`, money advice is written from the closest entry, and with `ASSISTANT_DOCUMENTS` the model also
picks a document from the titles (`_second_look`). That document is quoted only if it is also in the word search's top 3.

Two graders can check this on plain Gemma (add-on off). Each has its own switch; A is off and B is on by default:

- **Grader A, retrieval.** Scores whether the chosen document or entry answers the question. A document must reach `FITS`
  (0.65); under `UNRELATED` (0.05) no titles are offered. With no fitting entry the assistant says it has no approved advice.
- **Grader B, answer.** If the written advice adds or changes something, the entry's own words are shown.
  The advice file's number rule comes first, then the NLI model (`adapters/nli.py`) or, without one, Gemma. Keep both.

Words that suggest the customer may be in danger go to the chat model's fixed reply before anything else.
`run.sh` starts llama-server with `--swa-full`. Without it the shared instructions are read again for most messages (mean reply 5.3 instead
of 3.2 seconds on 4 CPU cores), so keep it on a server too. The customer's balance stands in the middle of the
model's instructions, so `prepare` reads them in five parts when a chat opens: the first greeting takes about 2 seconds instead of 13. A message goes first. A message with nothing to go on (`_unheard`, "ስለ ሲ") is asked again at once.
A question takes about 1 second and advice about 10 without a GPU; with the graders on, about 5 and 15 to 30.

The thresholds are constants at the top of `assistant.py`: `ROUTE_CONFIDENCE` 0.6, `ANSWER_SCORE` 0.25,
`CHOICE_SCORE` 0.1, `ANSWER_MARGIN` 0.85.

### How speech works

- **Addis Scribe** (`adapters/scribe.py`): the open model, 4-bit, on this machine with sherpa-onnx. Never call Addis AI's online
  service instead: sound must not leave the computer. It has no `letter_times` and no confidence score.
- **Hohe** (`adapters/hohe.py`): a CTC model plus a 5-gram language model. `letter_times` also says when each letter is
  heard, which the voice needs. It writes numbers as words and gives no confidence score.
- **What to say** (`spoken.py`): every number becomes Amharic words, and balances are read from the account figures, not
  from the sentence on the screen. The voice model must never see digits.
- **Chatterbox** (`adapters/chatterbox.py`): speaks one sentence at a time. It ignores the doubled-consonant mark ፟, so
  for words in `data/gemination.json` the adapter makes the speech once, finds each marked consonant with
  `letter_times`, repeats the sound there for 80 ms, and makes the wave again. Without Hohe nothing is held. Writing the
  letter twice was tried and added extra syllables.
- **Ready clips** (`clips.py`): a sentence that was recorded in advance plays at once and only the rest is made. A clip belongs
  to one exact sentence and one voice, so a changed sentence is made fresh until it is recorded again. Balances, names and
  the chat model's words are never recorded.
- Without a GPU, Hohe takes about 2 to 6 seconds a clip, and Chatterbox about 50 seconds for one balance.
- **Answers go first** (`turns.py`): without a GPU the voice stops between two steps while an answer is being made (90 seconds
  at most for one speech), and gives up when the listener has gone. New speech is begun only after 2.5 quiet seconds.
- The voice model adds an inaudible watermark to its audio. Leave it in.

### Files

| File, in `src/bank_assistant/` | Role |
|---|---|
| `assistant.py` | The order of decisions. Start here |
| `ports.py` | A Protocol for each replaceable part. To swap a model or the bank API, write an adapter and wire it in `build.py` (speech and voice: `api/app.py`) |
| `adapters/oracle.py` | The expert: explains the whole knowledge base, and checks each explanation |
| `facts.py` | The list of facts about one chat: how it is updated, searched and asked |
| `memory.py` | Whether a message asks about something said earlier in the chat |
| `models.py` | Data shared by every part: `Route`, `ReplyKind`, `Reply`, `Session`, `Trace` |
| `flows.py` | The transfer and bill graph: steps, next question, what a changed detail clears |
| `scams.py` | Which stories get the scam warning |
| `guard.py`, `flags.py` | Misuse: the model recognises it from the meaning, the customer gets the bank's polite no, and staff get a note after a few times: a code, the kinds and the days, never the customer's id, words or chat |
| `names.py` | The bank's own name and its app's, from a private file |
| `banks.py` | Other banks' names and usual account number lengths, from a private file |
| `turns.py` | The voice waits while an answer is being made |
| `clips.py` | Which sentences are played from a recording |
| `replies.py` | Every fixed Amharic sentence. New ones go here, not in the logic |
| `amharic.py` | Folds letters that sound the same, stems words, masks numbers for the log |
| `adapters/` | Addis Scribe, Hohe, Chatterbox, the made-up bank, the audit log |
| `web/index.html` | The whole screen |

Outside `src/`: `demo/engine.js` is a JavaScript copy of the rules, so the demo page works with no server. Its replies
are read aloud from clips recorded in `demo/voice/`. `data/questions_eval.json` holds the made-up test questions.

### Things that must stay true

- **It reads and never writes.** `BankAccounts` has no method that changes an account. Transfers, payments and
  card blocks are recognised and declined.
- **It does not act on a guess.** Below `ROUTE_CONFIDENCE` it does not act on the route; it tries the documents or asks.
- **It never offers what is not there.** Nobody stands behind the demo, so `HANDOFF` says so instead of offering to connect.
- **Balances come only from the bank API**, and answers quote the document. A number that is not in the document
  is rejected.
- **A customer's balance and chat are shared with nobody** (decided). The audit log holds a hash of the session id and what was decided, and no words, names or sums: a detail
  of a step is logged only if it is named in `LOGGED` (`assistant.py`).
- Tune thresholds on the `dev` sets, never on the `test` sets.
- **Only for a demo:** choosing a customer instead of logging in. In a real app the customer id must come from the login
  token.

### After you change something

| Changed | Also do, in `amharic-assistant/` |
|---|---|
| Rules, replies, documents or thresholds | Copy any new logic into `demo/engine.js`, then `python scripts/build_demo.py && python scripts/check_demo.py`. It must report `0 different` |
| `amharic.py` or `router.features` | `python scripts/train_router.py`, then `python scripts/evaluate.py` |
| A sentence in `replies.py`, or `gemination.json` | `python scripts/record_clips.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR data/clips`: only new sentences are recorded, 15 to 60 seconds each without a GPU. Until then that sentence is made fresh |
| `run.sh` | Run it with bash 3.2, the version on every Mac: `bash -n` with a newer one misses errors. For example, no `case` inside `$(...)` |
| Routing or search | `python scripts/evaluate.py`, and compare `results/evaluation.md` with the version before |
| A reply that the demo reads aloud, or `gemination.json` | `python scripts/record_demo.py ...`: needs the models, up to an hour without a GPU. Until then a changed reply has no listen button |

Training, evaluation and `check_demo.py` need `sh scripts/get_data.sh` first; training also needs the `train` extra,
and `check_demo.py` needs Node.

## Composite RAG

```bash
uv sync
uv run pytest tests     # name the folder: a bare `pytest` here also collects amharic-assistant/ and fails
uv run uvicorn ai_chatbot.api.http.app:app --port 8000   # needs .env and Gemma running (amharic-assistant/run.sh)
```

`Orchestrator.run` in `src/ai_chatbot/rag/pipeline.py` owns the control flow over one `RAGState`:

1. **Plan** (`planner.py`): `SINGLE`, `PARALLEL` or `CHAINED` retrieval, with sub-queries.
2. **Execute** (`executor.py`): run each branch. A cross-encoder (`grader.py`) grades what was retrieved; a poor result
   is retried with BM25 and a rewritten query.
3. **Generate:** one short answer from the numbered passages.
4. **Verify** (`verifier.py`): an NLI model checks that the evidence supports the answer. If not, the orchestrator moves
   to a stronger strategy, and answers "I don't know" when none is left.

`systems.py` wires six versions, from `baseline` to `composite`; `API_SYSTEM` in `.env` picks the one served at
`POST /ask`. `rag/ports.py` defines the parts. Only a `Generator` may call the LLM, and each call is charged to the
question's budget (`LLM_BUDGET`). Design: `docs/architecture.md`. Results: `results/ablation.md`.
