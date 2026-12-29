# Architecture: Amharic bank assistant

How the proof of concept in `amharic-assistant/` turns a spoken or typed request into a spoken or written reply, and
which models it uses. For commands and rules see [CLAUDE.md](CLAUDE.md). The separate English RAG project is described in
[docs/architecture.md](docs/architecture.md).

## Overview

```mermaid
flowchart LR
    V([Voice]) --> STT["Speech to text<br/>Addis Scribe or Hohe"]
    STT --> T[Text]
    K([Typing]) --> T
    T --> G["Guard<br/>rules"]
    G --> R["Router<br/>small classifier"]
    R -->|balance| B["Balance path<br/>rules + bank API"]
    R -->|question or unsure| Q["Question path<br/>BM25 search"]
    R -->|transfer, card,<br/>bill, spending| N["Not available yet"]
    B --> P[Reply text]
    Q --> P
    N --> P
    P --> S["Numbers to words<br/>rules"]
    S --> TTS["Text to speech<br/>Chatterbox Amharic"]
    TTS --> O([Voice])
```

Speech is only a way in and a way out. The middle works on text, so typed and spoken requests take the same path.

## Models

**An LLM is optional, and off unless a model folder is set.** Without it, only the speech steps use large neural models. The decisions are made by a small classifier
and plain code, and answers quote the bank's documents word for word.

| Step | Model | Kind | Download | Licence |
|---|---|---|---|---|
| Speech to text, used by `run.sh` | [Addis Scribe](https://huggingface.co/addisai/addis-scribe-streaming) (`addisai/addis-scribe-streaming`) | streaming transducer; its makers' own 4-bit files, run by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) without PyTorch | 0.4 GB | OpenMDW-1.1 |
| Speech to text, the other choice | [Hohe](https://huggingface.co/snapwre/hohe-asr-amharic) (`snapwre/hohe-asr-amharic`) | wav2vec2-BERT with CTC, 600M parameters, plus a 5-gram language model | about 3 GB | CC BY 4.0 |
| Text to speech, Amharic part | [Chatterbox Amharic](https://huggingface.co/gabar-tech/chatterbox-amharic) (`gabar-tech/chatterbox-amharic`) | LoRA adapter and Ethiopic letters added to the tokenizer | about 0.2 GB | CC BY-SA 4.0 |
| Text to speech, base | [Chatterbox Multilingual v3](https://huggingface.co/ResembleAI/chatterbox) (`ResembleAI/chatterbox`) | 0.5B transformer that writes speech tokens, plus a decoder that turns them into sound | about 3 GB | MIT |
| Understanding the request | Our own, `data/router.json` | TF-IDF with logistic regression | in the repository | trained on [INJONGO](https://huggingface.co/datasets/masakhane/InjongoIntent), Apache 2.0 |
| Finding the document | None | BM25 in plain Python | none | none |
| Writing the answer | None | Quotes the document | none | none |
| Conversation, optional | Gemma 4 E4B with a private trained add-on | 4-bit, run by llama.cpp | not in this repository | see the model's own licence |

All of them run on our own machine. No customer text or audio goes to an outside service. The one exception is the
static demo page: it has no server, so its microphone uses the browser's own speech service, and it is for made-up
requests only.

No speech model is a final choice. Both still have to be tested on people speaking real banking requests.

## Speech to text: Addis Scribe or Hohe

Code: `adapters/scribe.py`, `adapters/hohe.py` and the recorder in `web/index.html`. The first two steps and the last are
the same for both. `ASSISTANT_SCRIBE_DIR` or `ASSISTANT_HOHE_DIR` picks the model; Hohe wins if both are set.

**Addis Scribe** runs on this machine, not through Addis AI's service, so no sound leaves the computer. The adapter adds 0.3
seconds of silence before the recording and 1.5 seconds after it, because the model can lose the first and last words
without them. It loads the model at the first recording and lets it go after three minutes without one, to save memory.

**With Hohe:**

1. The customer taps the microphone once. The page measures the room's noise for 0.3 seconds, then records until 1.5
   seconds of quiet, or 30 seconds at most.
2. The page converts the recording to 16 kHz mono WAV and sends it to `POST /api/transcribe`.
3. The network reads the whole recording in one pass and gives, for every 40 ms, a score for each letter. This method is
   called CTC. It does not write word by word, as Whisper does.
4. A beam search picks the best sentence by combining those scores with the 5-gram language model.
5. The language tag `[AMH]` is removed and the text goes back to the page, which sends it on like typed text. The audio
   is not stored.

Both write numbers as words, write no punctuation, and give no confidence score. So the safety check is in the
router: when the text is unclear, its confidence usually drops, and below 0.6 the assistant asks instead of acting.

## Understanding and answering

Code: `assistant.py`, which owns the order of every step.

With Gemma connected, the assistant also follows the conversation:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Recipient
    Recipient --> Amount
    Amount --> Way
    Way --> Number: this bank or phone
    Way --> Bank: another bank
    Way --> Wallet: wallet
    Bank --> Number
    Wallet --> Number
    Number --> Review: card shown, nothing sent
    Review --> Amount: a detail is changed
    Review --> [*]: yes or cancel
```

- **Transfers and bills** follow this graph (`flows.py`). Gemma reads the words; the code decides the next question.
  Details can come in any order, and a new recipient or way clears the old number. A balance or bank question half way
  is answered, and the transfer waits.
- **Other follow-ups** are rewritten by Gemma with what they refer to, and then answered from the documents as usual. So
  memory never supplies a bank fact.

1. **Guard:** stops empty or very long text, and PINs typed into the chat.
2. **Router:** picks one of nine routes with a confidence. Below 0.6 it does not act on the route.
3. **Balance path:** works out which of the customer's own accounts is meant and reads it from the bank API. The figures
   never come from a model.
4. **Question path:** finds the best public document. It quotes it if the match is clear, offers the closest titles to
   tap if not, and says so when there is no answer.
5. **Everything else:** transfers, card blocks, bills and spending are recognised, and the customer is told they are not
   available yet. The code has no way to change an account.

**With the chat model connected** (`adapters/gemma.py`), the rules still decide first. The model then replies to
greetings, transfers, bills and messages the rules could not place, and it can ask for what is missing over several
turns. It fills in a request as a card to look at, and no code can send it. Balances, quoted documents, refusals, lost
cards, spending and any question that a document is near stay with the rules. If the model fails, the fixed reply is used.
Its own replies are not checked against a document, so they can be wrong.

**Advice and a second search** can be added with an advice file. Money advice is worded from the closest entry. The model
also picks a document from the list of titles, which is quoted only if the word search ranked it in its top 3; otherwise
titles are offered to tap.

**Two graders** can check this. Each has its own switch (`ASSISTANT_GRADER_A`, off by default, and
`ASSISTANT_GRADER_B`, on by default). They ask the same model with its add-on switched off:

- **Grader A checks retrieval.** It scores whether the chosen document or entry answers the question. When no entry fits,
  the assistant says it has no approved advice.
- **Grader B checks the answer.** If the wording adds or changes something, the entry itself is shown instead. It
  does not notice that the entry is the wrong one for the question; that is grader A's job.

Testers can also switch grader A on the screen while the demo runs, separately for bank answers and for money advice.
A real customer's screen must not have these switches.

An LLM could also word the document answers. It would replace `PassageWriter` behind the `AnswerWriter` port. The
assistant already rejects any answer with a number that is not in the document.

## Text to speech: Chatterbox Amharic

Code: `spoken.py`, `gemination.py` and `adapters/chatterbox.py`.

1. **Numbers to words:** `18,450.75 ብር` becomes `አስራ ስምንት ሺህ አራት መቶ ሃምሳ ብር ከሰባ አምስት ሳንቲም`. Plain code does this, and
   tests check it, so the model never has to read digits.
2. **Mark doubled consonants:** words in `data/gemination.json` get the mark ፟, as in `ስድ፟ስት`.
3. **Text to speech tokens:** the transformer writes a list of speech tokens, 40 ms of sound each. It copies the voice in
   a sample of about ten seconds.
4. **Tokens to sound:** the decoder turns the tokens into a 24 kHz wave.
5. **Hold the doubled consonants:** the model ignores the mark, so the code finds each marked consonant in the sound, using
   Hohe's letter times. It repeats the token there twice, which adds 80 ms, and runs step 4 again.
6. **Watermark:** the model's inaudible watermark is added, so the audio can be recognised as computer-made.

`GET /api/speak` takes the id of a reply, not text, so the voice can only say what the assistant said. Audio that
contains a balance is never cached.

## Where each part can be swapped

Every part sits behind a Protocol in `ports.py`. A new model needs one new class and one changed line.

| Port | Today | Wired in |
|---|---|---|
| `SpeechToText` | `ScribeSpeech` or `HoheSpeech` | `api/app.py` |
| `TextToSpeech` | `ChatterboxVoice` | `api/app.py` |
| `Router` | `LinearRouter` | `build.py` |
| `Retriever` | `Bm25Retriever` | `build.py` |
| `AnswerWriter` | `PassageWriter` | `build.py` |
| `BankAccounts` | `DemoBank`, made-up accounts | `api/app.py` |
| `AuditLog` | `JsonlAudit` | `api/app.py` |

The voice uses Hohe's `letter_times` for the doubled consonants. Addis Scribe has no such method, so with it those
consonants are not held.

## Measured so far

Measured in December 2026 on 4 CPU cores with no GPU.

| What | Result |
|---|---|
| Router, typed requests by native speakers | 626 of 640 right; banking requests 170 of 176 |
| Hohe, 320 random clips of people reading, from [Dataset.ET](https://huggingface.co/datasets/snapwre/amharic-speech) | 19.5% of words wrong; its makers report 16.1% on the full test set |
| Speech to intent, 48 banking requests spoken by Chatterbox | Addis Scribe 46 right and Hohe 45, against 47 when typed |
| Addis Scribe on 310 of those same clips | 24.4% of words wrong, against 19.6% for Hohe |
| Addis Scribe, time for one short request, with Gemma and the voice loaded | about 2 seconds; 4 for the first, which loads the model |
| Addis Scribe, memory | about 0.5 GB while listening |
| Hohe reading Chatterbox back, 15 sentences | 11.3% of words wrong, against 12.2% for people reading the same sentences |
| Hohe, time for one clip | about 2 to 6 seconds |
| Chatterbox, time to say one balance | about 50 seconds |

Live reading aloud therefore needs a GPU. It has not been timed on one. Speech to intent has only been measured with a
computer voice, and amounts and names heard from real speech have not been measured at all.

## Voices looked at and not used

| Model | Why not |
|---|---|
| OmniVoice Amharic | Its card says Apache 2.0, but the base model allows only non-commercial use |
| `facebook/mms-tts-amh` | Non-commercial licence |

Check the licence of the base model as well as the Amharic version before adding any model.
