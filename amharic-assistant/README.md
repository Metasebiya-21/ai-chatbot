# Amharic bank assistant: release 1 prototype

A customer asks in Amharic, typed or spoken, and gets their balances or an answer from the bank's
documents. It can read and never write: requests to send money, pay or block a card are recognised
and declined. **Every customer, account, rate and rule here is made up.**

It lives beside the RAG project in this repository and changes nothing in it. It borrows its ideas:
ports for every model, code that decides, answers checked against the source, and a trace of each step.

## Run it

```bash
cd amharic-assistant
uv venv && uv pip install -e ".[dev]"
uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000   # then open http://localhost:8000
uv run --no-sync pytest
```

Speech needs the Hohe model (about 3 GB, CC BY 4.0) and its own extra:

```bash
uv pip install -e ".[speech]"
hf download snapwre/hohe-asr-amharic --local-dir models/hohe
ASSISTANT_HOHE_DIR=models/hohe uv run --no-sync uvicorn bank_assistant.api.app:app --port 8000
```

## How a message is handled

```
speech -> text -> guard -> router -> balance path  -> bank API  -> fixed Amharic sentence
                                  -> question path -> documents -> the document's own words
```

| Part | File | What it does |
|---|---|---|
| Guard | `assistant.py`, `balances.py` | Stops PINs typed into the chat and over-long messages |
| Router | `router.py` | Small classifier, under a millisecond on a CPU. Below 0.6 confidence it does not act |
| Balance path | `balances.py`, `adapters/demo_bank.py` | Finds the account meant; figures come only from the bank API |
| Question path | `search.py` | Finds one document and quotes it, or offers the closest ones to tap |
| Sentences | `replies.py` | Every fixed Amharic sentence, in one file for review |
| Speech | `adapters/hohe.py` | Speech to text on your own machine; audio is not stored |
| Listening | `web/index.html` | Records after one tap, stops by itself 1.5 seconds after the customer stops talking |
| Reading aloud | `spoken.py`, `/api/speak` | Turns amounts into Amharic words, then hands them to a voice model. **No voice model is connected yet**, so the button stays hidden |
| Audit | `adapters/audit.py` | One line per message: masked text, decision, timings, no balances |

To swap a part, write a class with the same methods as its port in `ports.py` and pass it in `build.py`
(speech: `api/app.py`).

## Results

- **Understanding the request:** 626 of 640 correct on the Amharic test split of
  [INJONGO](https://huggingface.co/datasets/masakhane/InjongoIntent) (native speakers), and 170 of 176 banking requests.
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
- **A voice model** for reading aloud. Write a class with `speak(text) -> wav` and pass it to `create_app` in
  `api/app.py`. Check the licence of its base model too, not only of the Amharic version.

## Rebuild

```bash
sh scripts/get_data.sh                       # INJONGO, Apache 2.0
uv pip install -e ".[train]"
python scripts/train_router.py               # data/router.json
python scripts/evaluate.py                   # results/evaluation.md
python scripts/build_demo.py && python scripts/check_demo.py   # static demo page in dist/
```

The static demo runs a JavaScript copy of the rules in `demo/engine.js`. `check_demo.py` compares it with the
Python assistant on about 1,170 messages and fails if any reply differs.
