# Architecture: Amharic bank assistant

How the proof of concept in `amharic-assistant/` turns a spoken or typed request into a spoken or written reply, and
which models it uses. For commands and rules see [CLAUDE.md](CLAUDE.md). The separate English RAG project is described in
[docs/architecture.md](docs/architecture.md).

## Overview

```mermaid
flowchart LR
    SCREEN["Screen<br/>microphone, text box,<br/>read aloud"]
    subgraph HOST["One machine: no customer text or audio goes to an outside service"]
        STT["Speech to text<br/>Addis Scribe"]
        GUARD["Guard<br/>stops typed PINs,<br/>empty or long text"]
        MEMORY["Memory<br/>Gemma rewrites<br/>short follow-ups"]
        ROUTER["Router<br/>small classifier"]
        subgraph PATHS["One of these answers"]
            FIXED["Fixed replies<br/>lost card, spending, possible fraud,<br/>refusals, bank staff"]
            TASK["Transfers and bills<br/>state graph, ends in a card,<br/>sends nothing"]
            BALANCE["Balance<br/>plain code"]
            QUESTION["Bank question<br/>quotes a document<br/>(grader A, off)"]
            ADVICE["Money advice<br/>words one entry<br/>(grader B, on)"]
            CHAT["Chat<br/>greetings and the rest"]
        end
        BANK[("Bank accounts<br/>made-up data")]
        DOCS[("Bank documents")]
        ENTRIES[("Advice entries")]
        GEMMA["Gemma<br/>run by llama.cpp"]
        REPLY["Reply<br/>text, card,<br/>accounts, source"]
        TTS["Text to speech<br/>numbers to words,<br/>then Chatterbox"]
        AUDIT[("Audit log<br/>digits masked")]
    end
    PAY["Not built: confirm, then PIN or biometrics,<br/>then the bank's transfer and card services"]

    SCREEN -->|recording| STT
    STT -->|text heard| SCREEN
    SCREEN -->|message| GUARD
    GUARD --> MEMORY --> ROUTER
    MEMORY -->|open transfer or bill| TASK
    ROUTER --> PATHS
    TASK <-->|checks amount| BANK
    BALANCE <--> BANK
    QUESTION <-->|word search| DOCS
    ADVICE <--> ENTRIES
    TASK <-->|reads names| GEMMA
    QUESTION <-->|picks by meaning| GEMMA
    ADVICE <-->|picks, words, grades| GEMMA
    CHAT <--> GEMMA
    PATHS --> REPLY
    REPLY -->|text| SCREEN
    REPLY --> TTS -->|sound| SCREEN
    REPLY --> AUDIT
    TASK -.-> PAY

    classDef model fill:#1240e0,stroke:#1240e0,color:#ffffff
    classDef planned stroke-dasharray: 6 5
    class STT,TTS,GEMMA model
    class PAY planned
```

This is the assistant as `amharic-assistant/run.sh` starts it. Blue boxes are AI models. The language model in every
drawing here is Gemma version 7. Hohe can take Addis Scribe's place. Without the models, the rules, word search and fixed
replies still work as a typed chat.

Speech is only a way in and a way out. The middle works on text, so typed and spoken requests take the same path.

## Sequences

Solid arrows are requests and dashed arrows are answers.

### Balance, asked by voice

Typed requests start at “same text”. The balance never comes from a model: the bank’s data fills a fixed Amharic
sentence. Audio of a balance is never stored.

```mermaid
sequenceDiagram
    participant P0 as Customer
    participant P1 as Screen
    participant P2 as Assistant<br/>server and rules
    participant P3 as Addis Scribe<br/>speech to text
    participant P4 as Bank accounts<br/>made-up data
    participant P5 as Chatterbox<br/>text to speech
    P0->>P1: taps microphone, speaks
    Note over P1: stops after 1.5 seconds<br/>of quiet
    P1->>P2: recording
    P2->>P3: recording
    P3-->>P2: Amharic text
    P2-->>P1: text heard
    P1->>P2: same text
    Note over P2: guard: no PIN found<br/>router: balance, 0.6 or more
    P2->>P4: this customer’s accounts
    P4-->>P2: accounts and balances
    Note over P2: fills the fixed sentence<br/>writes the audit line
    P2-->>P1: reply and its id
    P1-->>P0: shows the balance
    opt The customer taps listen, or read aloud is ticked
        P1->>P2: reply id
        P2->>P5: the reply, with every number written in words
        P5-->>P2: sound
        P2-->>P1: sound
        P1-->>P0: speaks the reply
    end
```

### Question about the bank

A document is quoted only when two searches agree on it. A question about the bank is never answered from Gemma’s own
knowledge. Grader A is off by default; testers can turn it on from the screen.

```mermaid
sequenceDiagram
    participant P0 as Screen
    participant P1 as Assistant<br/>server and rules
    participant P2 as Bank documents<br/>word search
    participant P3 as Plain Gemma<br/>add-on off
    P0->>P1: question
    Note over P1: guard: no PIN found
    opt Short follow-up, such as “and the fee?”
        P1->>P3: rewrite it, using the chat so far
        P3-->>P1: the full question
    end
    Note over P1: router: a question,<br/>or not sure
    P1->>P2: search by words
    P2-->>P1: best 3 documents
    P1->>P3: which titles are closest in meaning?
    P3-->>P1: its best 2 titles
    opt Grader A is on
        P1->>P3: does the first document answer it?
        P3-->>P1: fits only from 0.65 up
    end
    alt Gemma’s first title is also in the best 3 (and fits, if grader A is on)
        Note over P1: quotes the document
        P1-->>P0: answer and its source
    else The two searches do not agree
        P1->>P3: is it about the bank’s services?
        P3-->>P1: yes, or no
        P1-->>P0: yes: titles to tap,<br/>or “no answer”
        Note over P1: no: money advice may<br/>answer, then chat
    end
```

### Money advice, with grader B

Used when the rules have no sure answer and the question is not about the bank’s services. Entries on fraud, cards and
PINs skip the wording step and are shown word for word. Drawn with grader A off, as by default.

```mermaid
sequenceDiagram
    participant P0 as Screen
    participant P1 as Assistant<br/>server and rules
    participant P2 as Advice entries<br/>drafts
    participant P3 as Plain Gemma<br/>add-on off
    participant P4 as Gemma<br/>add-on on
    P0->>P1: “I can’t save money”
    Note over P1: rules: no sure answer
    P1->>P3: is this about money advice?
    P3-->>P1: yes
    P1->>P3: which entries are closest?
    P3-->>P1: up to 3 entries
    P1->>P2: closest entry
    P2-->>P1: entry text
    P1->>P4: word this entry for the customer, and add nothing
    P4-->>P1: wording
    Note over P1: grader B, part 1:<br/>no new numbers, by code
    P1->>P3: grader B, part 2:<br/>does it stay within the entry?
    P3-->>P1: score
    alt Grader B passes
        P1-->>P0: Gemma’s wording,<br/>marked as a draft
    else Grader B fails
        P1-->>P0: the entry itself,<br/>marked as a draft
    end
```

### Transfer request

Bills work the same way. The code owns the open request and writes every question; Gemma only reads names, and is not
asked when the code can read the whole answer. A balance or bank question half way is answered, and the transfer waits.
The last block is planned, not running today.

```mermaid
sequenceDiagram
    participant P0 as Customer
    participant P1 as Screen
    participant P2 as Assistant<br/>server and rules
    participant P3 as Bank accounts<br/>made-up data
    participant P4 as Plain Gemma<br/>add-on off
    loop For each message, until the card is complete
        P0->>P1: “send 500 birr to Abebe”
        P1->>P2: message
        Note over P2: guard, then the open<br/>transfer or the router
        Note over P2: code reads amounts,<br/>numbers and the way
        P2->>P4: which names are in this message?
        P4-->>P2: recipient, bank or wallet
        P2->>P3: accounts
        P3-->>P2: balances
        Note over P2: is the amount covered?<br/>what is still missing?
        alt A detail is missing
            P2-->>P1: the next question
            P1-->>P0: “which way?”
        else Every detail is known
            P2-->>P1: card, and “nothing was sent”
            P1-->>P0: card with a cancel button
        end
    end
    P0->>P1: “yes”
    P1->>P2: message
    P2-->>P1: closed, nothing was sent
    opt Not built: confirm and pay
        P0->>P1: confirms, then enters PIN<br/>or biometrics in the app
        P1->>P2: approval, never the PIN
        P2->>P3: transfer, one key for each<br/>card, so two taps pay once
        P3-->>P2: result
        P2-->>P1: result
    end
```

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
- **Questions about the chat itself** ("what is my shop's rent?") are answered from a short list of facts. After a reply,
  Gemma updates the list in the background: a new value replaces the old one (`facts.py`). It also gets the last 5
  messages and the 5 closest earlier ones of the same chat, found by word search (`ASSISTANT_CHAT_SEARCH=off` leaves these
  out). No other chat is ever searched, and PINs, balances and account numbers are never kept. If nobody said it, the
  assistant says so. Weak spot: after a correction the old value sometimes comes back.

1. **Guard:** stops empty or very long text, and PINs typed into the chat.
2. **Router:** picks one of nine routes with a confidence. Below 0.6 it does not act on the route.
3. **Balance path:** works out which of the customer's own accounts is meant and reads it from the bank API. The figures
   never come from a model.
4. **Question path:** finds the best public document. It quotes it if the match is clear, offers the closest titles to
   tap if not, and says so when there is no answer.
5. **Everything else:** transfers, card blocks, bills and spending are recognised, and the customer is told they are not
   available yet. The code has no way to change an account. (With the chat model, transfers and bills become a card to look
   at. See below.)

**With the chat model connected** (`adapters/gemma.py`), the rules still decide first. The model then replies to
greetings, transfers, bills and messages the rules could not place, and it can ask for what is missing over several
turns. It fills in a request as a card to look at, and no code can send it. Balances, quoted documents, refusals, lost
cards, spending and any question that a document is near stay with the rules. If the model fails, the fixed reply is used.
Its own replies are not checked against a document, so they can be wrong.

**The expert** explains the bank's documents in its own words (`adapters/oracle.py`, `ASSISTANT_EXPERT`, on by default).
Plain Gemma has every public document in its instructions, together with the last 8 messages. So it can give an overview of
everything, explain one subject, answer "and the second one?", and combine several documents.

```mermaid
flowchart LR
    Q["A question about the bank,<br/>or a short message<br/>after an explanation"] --> E["Plain Gemma with<br/>all documents and the<br/>last 8 messages"]
    E --> N{"Every number<br/>in the pages<br/>it names?"}
    N -- yes --> G{"Nothing added?<br/>(grader B's question)"}
    G -- yes --> S["Its explanation, with the<br/>pages to tap"]
    N -- no --> D["The page's own words,<br/>or titles to tap"]
    G -- no --> D
```

- 108 documents are about 10,000 tokens. They are read once (about 2 minutes on 4 CPU cores), stay loaded in a slot of
  llama-server that nothing else uses, and are kept on the disk for the next start. This works up to a few hundred documents; a larger
  collection needs a search in front of it again.
- Transfers, balances, lost cards, PINs, scam warnings, money advice and questions about the chat itself do not go to it.
- The check can miss an addition, and it does not notice an answer that is true but beside the question.

**Advice and a second search** can be added with an advice file. Money advice is worded from the closest entry. The model
also picks a document from the list of titles, which is quoted only if the word search ranked it in its top 3; otherwise
titles are offered to tap.

**Two graders** can check this. Each has its own switch (`ASSISTANT_GRADER_A`, off by default, and
`ASSISTANT_GRADER_B`, on by default). They ask the same model with its add-on switched off:

- **Grader A checks retrieval.** It scores whether the chosen document or entry answers the question. When no entry fits,
  the assistant says it has no approved advice.
- **Grader B checks the answer.** If the wording adds or changes something, the entry itself is shown instead. It
  does not notice that the entry is the wrong one for the question; that is grader A's job. A small NLI model can do
  this check instead of Gemma (`ASSISTANT_NLI_DIR`): it is faster and stricter. bge-m3-zeroshot-v2.0-c in 8 bits, 1.1 GB.

**"Answer or say not found"** is a further check for bank answers (`ASSISTANT_CHECK_ANSWER`, off by default). Before a
document is quoted, plain Gemma gets only the question and that document, and either answers or says that the answer is
not there. Then the customer is told so and can still open the document. Gemma's wording is never shown. With the check
on, a message that a bank document is near never gets the model's own words either.
A worry about money that no document answers goes on to the approved advice; a question about the bank ends with "not found".

Testers can also switch this check and grader A on the screen while the demo runs, grader A separately for bank answers
and for money advice.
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
| Router, typed requests by native speakers | 628 of 640 right; banking requests 171 of 176 |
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
