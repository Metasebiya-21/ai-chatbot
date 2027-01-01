# Run the demo with Gemma on a Mac

It runs on the processor only, with no graphics card, and nothing you type or say leaves the Mac. For internal testing.

## What the Mac needs

| | |
|---|---|
| macOS | 13.3 or newer. The voice needs an Apple chip (M1 or newer); an Intel Mac runs everything but the voice |
| Memory | Gemma, the microphone and the voice together need about 10 GB. With 8 GB the Mac has to swap to disk, so it starts but is slow: close every other app first. 16 GB is comfortable |
| Free disk | 9 GB |
| Internet | about 6.5 GB to download, the first time only |

The microphone and the Chatterbox voice are always on. The first time, the chat opens before they have finished
installing: the screen shows how far each one is, and they turn on by themselves, the microphone first. If the connection drops, it tries again and carries on. Every reply is read aloud. Untick **መልሶችን በድምፅ አንብብ** to stop that; the browser remembers your choice, and **አዳምጥ** under a reply still reads that one.

To speak, tap the microphone button and talk. It stops by itself 1.5 seconds after you stop talking, shows what it heard
and answers. The browser asks once if it may use the microphone: allow it. The speech recognition is Addis Scribe,
running on the Mac. It can mishear a name or an amount, so check them on the card.

## First time

1. Download `gemma-pack.zip`, which you get separately from this repository. It holds the private files. Leave it in
   Downloads.
2. Open Terminal and paste this. It makes a new folder, so any copy of the project you already have stays as it is:

```bash
cd ~
git clone -b claude/project-thread-8lfz7b https://github.com/Metasebiya-21/ai-chatbot.git bank-demo
cd bank-demo/amharic-assistant
bash run.sh
```

It finds the pack in Downloads by itself, zipped or unpacked. Smaller updates (`answer-clips.zip`, `advice-update.zip`) are
found there too: leave them in Downloads and run the same command. If you keep it elsewhere, add its path after `run.sh`.

The command checks the Mac, downloads what is missing and opens the demo in your browser. If the download stops, run
`bash run.sh` again: it carries on where it stopped.

## Every time after that

```bash
cd ~/bank-demo/amharic-assistant
bash run.sh
```

A newer `gemma-pack.zip` in Downloads is put in by itself. The model file is made from the one that is already there,
so only 60 MB more is downloaded; it needs 3.5 GB of free disk for a moment.

The demo now starts with the trained Gemma, which understands each message first. To go back, stop it and start it with:

| Command | What runs |
|---|---|
| `bash run.sh` | The trained Gemma |
| `ASSISTANT_UNDERSTAND=off bash run.sh` | The earlier design with Gemma version 7 |
| `ASSISTANT_GEMMA=6 bash run.sh` | The earlier design with Gemma version 6 |

All three use the same model file. The first start after a change reads the whole knowledge base once, which takes a few minutes.

The log (`logs/audit.jsonl`) holds what was decided for each message and how long it took, and no words, names or sums. Leave
`ASSISTANT_AUDIT_WORDS` off: it adds the words, and is only for tests with made-up customers. Lines written by earlier versions still hold words.

To stop it, press Control and C in the Terminal window. To get the newest code, run `git pull` before `bash run.sh`.

## What to expect

- After a start, Gemma first reads its instructions and the whole list of answers. "Ready" appears when that is done, after
  about 3 minutes on our 4-core test computer the first time, and about 2 minutes later. A changed list of answers is read again. After that an
  explanation took 8 to 20 seconds and money advice 10 to 30. Your Mac may be faster or slower.
- Fixed replies and the bank's answers are recorded in advance and play at once. Balances, names and what Gemma writes are
  made fresh.
- The voice is slow without a graphics card when it makes something fresh: on our test computer a reply of two or three sentences took about 70 seconds to
  prepare, and longer on a Mac that is short of memory. The button says በመዘጋጀት ላይ… while it works. A reply you have
  heard plays again at once.
- The voice does not hold doubled consonants here, because that needs a different speech recognition model (Hohe), which is too large here.
- Balances answer at once. They do not use Gemma.
- The **Testers** switches above the text box turn grader A and the "Answer or say not found" check on and off. See [CLAUDE.md](../CLAUDE.md).

## If something goes wrong

| You see | Do this |
|---|---|
| The microphone is blocked | Allow it in the browser: the icon beside the address. On a Mac also System Settings, Privacy & Security, Microphone |
| `Stopped: the private files are missing` | You have an older copy. Run `git pull`, then `bash run.sh` |
| `git: command not found`, or a window about developer tools | Accept the installation, then paste the commands again |
| `Memory is short` | It still starts. Close other apps and browser tabs, then start it again |
| `The speech is ready. Tap the button again` | The browser blocks sound that starts late. Tap the button once more |
| `The voice could not be installed` | The chat still works. Run `bash run.sh` again later. If it still fails, send us the lines above that message |
| No **አዳምጥ** button | You have an older copy, or an Intel Mac. Run `git pull`, then `bash run.sh` |
| `Gemma is already running` | Close the other Terminal window that runs it. If there is none, run `pkill llama-server` |
| `llama.cpp does not start on this computer` | Send us the message that the command it names prints |
| Replies stop coming | Look at the last lines of `private/app/brain/llama.log` |

To remove everything, delete the `bank-demo` folder.
