# Amharic bank assistant: release 1 prototype

A customer asks in Amharic, typed or spoken, and gets their balances or an answer from the bank's
documents. It can read and never write: requests to send money, pay or block a card are recognised
and declined. **Every customer, account, rate and rule here is made up.**

It lives beside the RAG project in this repository and changes nothing in it. It borrows its ideas:
ports for every model, code that decides, answers checked against the source, and a trace of each step.

## Run it

**With Gemma, on a Mac:** follow [MAC.md](MAC.md). It is one command, `bash run.sh`. Without Gemma, as a typed chat with
fixed replies:

```bash
cd amharic-assistant
uv venv && uv pip install -e ".[dev]"
uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000   # then open http://localhost:8000
uv run --no-sync pytest
```

`run.sh` sets up the microphone by itself with [Addis Scribe](https://huggingface.co/addisai/addis-scribe-streaming)
(0.4 GB, OpenMDW-1.1), on this computer. By hand: `uv pip install -e ".[listen]"`, download the files listed in
`scripts/get_gemma.py` (`SPEECH_FILES`), and set `ASSISTANT_SCRIBE_DIR` to their folder.

The other choice is Hohe (about 3 GB, CC BY 4.0), with its own extra:

```bash
uv pip install -e ".[speech]"
hf download snapwre/hohe-asr-amharic --local-dir models/hohe
ASSISTANT_HOHE_DIR=models/hohe uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000
```

Reading aloud needs [Chatterbox Amharic](https://huggingface.co/gabar-tech/chatterbox-amharic) (adapter CC BY-SA 4.0, base model MIT).
It ran here on Python 3.11. Without a GPU one answer can take about a minute to say, so live use needs one:

```bash
uv pip install -e ".[speech,voice]"
hf download gabar-tech/chatterbox-amharic --revision ddaf3dfe40a094d725f28a45132713a68c23849f --local-dir models/voice
hf download ResembleAI/chatterbox t3_mtl23ls_v3.safetensors s3gen.pt ve.pt conds.pt --revision 5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18 --local-dir models/voice-base
ASSISTANT_HOHE_DIR=models/hohe ASSISTANT_VOICE_DIR=models/voice ASSISTANT_VOICE_BASE_DIR=models/voice-base \
  uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000
```

Every clip carries the model's inaudible watermark; leave it in.

Amharic spelling does not show doubled consonants, and the model ignores the ፟ mark. `data/gemination.json` lists the
words to say with one, and `adapters/chatterbox.py` holds those consonants 80 ms longer. This needs the Hohe model too,
to find the consonant in the sound. The list was written by Claude and needs a native speaker's check.

The chat model is optional and not in this repository. With its folder and
[llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server` on PATH), it replies where the rules have no answer
and fills in transfers and bills to look at. Nothing is ever sent. On 4 CPU cores a reply took about 1 to 5 seconds,
and the first one about 10:

```bash
ASSISTANT_GEMMA_DIR=/path/to/gemma/app uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000
```

Two more variables work with it: `ASSISTANT_ADVICE_FILE`, a Python file with advice entries and the two graders, and
`ASSISTANT_DOCUMENTS`, a JSON file to use instead of the made-up `data/documents.json`. The
first grader (does it fit the question?) is off and the second (does the answer stay within the entry?) is on; set
`ASSISTANT_GRADER_A` or `ASSISTANT_GRADER_B` to `on` or `off` to change that. Two switches
above the text box do the same for the first grader while the app runs. On 4 CPU cores a question took about
1 second and advice about 10 without them, and about 5 and 15 to 30 with them. A third switch, "Answer or say not found" (`ASSISTANT_CHECK_ANSWER`, off by default), lets Gemma say that the chosen document does not hold the answer.
After a start, `GET /api/demo` says `"ready": true` once the model has read its instructions and the titles, about a minute without a GPU.


## The shop (first try, off by default)

With `ASSISTANT_SHOP=on` beside `ASSISTANT_UNDERSTAND=on` the same assistant also finds, compares and prepares to buy things, and says
what stays in the account. The short call that hears the wish gets one more word, `shop`; the shop has its own two short calls
(`adapters/shopper.py`), its look-up, basket and sums (`shop.py`) and the checks around them (`shopping.py`). "Can I afford it" uses the
figures of `planning.py`. Buying and cancelling an order stop at a card that only a yes in the very next message confirms, and nothing is
bought. Products, stores and orders are made up (`data/demo_shop.json`, `adapters/demo_shop.py`). The Amharic is Claude's and has not been
checked by a native speaker. Start llama-server with `--cache-ram 2048`: with 1024 the instructions of the added calls push each other out
and now and then an answer takes 40 seconds longer.

The stores are other companies. `store_door.py` is the only door to them, and builds the whole message itself from fixed fields: the products, sizes
and counts from the store's own list, and the name, phone number and, for a delivery, the address that the customer entered in the app. Nothing from
the chat can enter it, there is no field for a note, and a name or an address that looks like money or an account number stops the whole message.
Where an order is, is asked by the order's number alone. `tests/test_store_door.py` tries to get more out. This release sends nothing at all.

The log of this version holds what was decided and how long it took, but no words, names or sums (`ASSISTANT_AUDIT_WORDS=on` only for tests).

### One pack for each company, and a shop of its own

`ASSISTANT_PACK=folder` loads everything about one company from `pack.json` in that folder (`packs.py`); no bank or shop is named in the code or in
the model's shared instructions. `"parts": ["bank", "shop"]` is a bank's app with a shop inside. `"parts": ["shop"]` is a shop of its own
(`shop_only.py`): no account is connected, and the model has no word for a transfer, a bill or a balance. `data/packs/demo_shop` is a made-up one:

```bash
ASSISTANT_PACK=data/packs/demo_shop ASSISTANT_GEMMA_DIR=... uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000
```

It still needs the private chat package for reading numbers and for the safety words. A real company's pack stays outside this repository.

## The customer's own transactions

With `ASSISTANT_UNDERSTAND=on` the assistant answers questions such as "how much did I spend this month", "compare it with
last month", "show my last three months" and "look at my spending and tell me what to cut". The model only says what to look
up and explains the result (`adapters/teller.py`); `spending.py` does every sum. Words with a number, a difference or a main
sum that is not in the facts are not shown. Months are Ethiopian, and a month that is not over is compared with the same days
of the month before. The transactions are made up (`adapters/demo_transactions.py`). Each
carries the registered name of the beneficiary, and everything is shown and grouped by that name. The type of transaction and a written
reason may be missing. What a payment was for is never guessed: the assistant asks, and keeps the answer for the rest of the chat. The Amharic has not been checked by a native speaker.

A customer who doubts the balance gets the latest entries and service charges, each with the balance after it. If the entries do
not explain the difference, the facts say so. A budget for a bonus, a trip or the days until the next salary is planned over
several messages: the model writes what a message adds, `planning.py` does the sums. Before all this a short call names the
feeling and the intent (`Teller.feel`), so no rule looks for certain words. A reply keeps only its first question.
Names are checked like numbers (`named.py`): the model lists who a reply names, and code refuses a name that is in neither the data nor
the customer's words, or a sum that is not that name's. Then the facts themselves are shown.

## How a message is handled

```
speech -> text -> guard -> router -> balance path  -> bank API  -> fixed Amharic sentence
                                  -> question path -> documents -> the document's own words
```

| Part | File | What it does |
|---|---|---|
| Guard | `assistant.py`, `balances.py` | Stops PINs typed into the chat and over-long messages |
| Router | `router.py` | Small classifier, under a millisecond on a CPU. It also learned from cut-off and misheard copies of its requests, and from amounts in words. Below 0.6 confidence it does not act: the chat model may name the service, but never a name or an amount |
| Balance path | `balances.py`, `adapters/demo_bank.py` | Finds the account meant; figures come only from the bank API |
| Question path | `search.py` | Finds one document and quotes it, or offers the closest ones to tap |
| Sentences | `replies.py` | Every fixed Amharic sentence, in one file for review |
| Speech | `adapters/scribe.py`, `adapters/hohe.py` | Speech to text on your own machine; audio is not stored |
| Listening | `web/index.html` | Records after one tap, stops by itself 1.5 seconds after the customer stops talking |
| Reading aloud | `spoken.py`, `adapters/chatterbox.py`, `/api/speak` | Turns amounts into Amharic words, then says them with the voice model. The button stays hidden when no voice is loaded |
| Audit | `adapters/audit.py` | One line per message: masked text, decision, timings, no balances |

To swap a part, write a class with the same methods as its port in `ports.py` and pass it in `build.py`
(speech: `api/app.py`).

## Results

- **Understanding the request:** 628 of 640 correct on the Amharic test split of
  [INJONGO](https://huggingface.co/datasets/masakhane/InjongoIntent) (native speakers), and 171 of 176 banking requests.
- **Questions:** on 37 made-up test questions, 27 of them answerable, 15 were answered at once, 7 had the right
  document one tap away, 4 were missed and 1 got the wrong document. All 10 unanswerable ones were declined.

Every request is in [results/evaluation.md](results/evaluation.md). The questions were written by the same
author as the documents, so real customers will do worse. Search choices are in
[results/search_comparison.md](results/search_comparison.md).

## Before real customers

- **Login.** Choosing a customer on the screen stands in for the bank app's login. The customer id must come from
  the login token.
- **Amharic review.** The sentences, documents and test questions were machine-written and need a native speaker.
- **Real documents and a real balance API.** Thresholds must be set again on the real documents.
- **Masking.** The audit log hides runs of four or more digits, but not names.
- **Sessions** live in one server's memory.
- **More doubled consonants**: the list covers what the demo says, not yet every word in the documents.

## Rebuild

```bash
sh scripts/get_data.sh                       # INJONGO, Apache 2.0
uv pip install -e ".[train]"
python scripts/train_router.py               # data/router.json
python scripts/evaluate.py                   # results/evaluation.md
python scripts/record_demo.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR  # demo/voice, about an hour without a GPU
python scripts/build_demo.py && python scripts/check_demo.py   # static demo page in dist/
```

The static demo runs a JavaScript copy of the rules in `demo/engine.js`. `check_demo.py` compares it with the
Python assistant on about 1,170 messages and fails if any reply differs.
