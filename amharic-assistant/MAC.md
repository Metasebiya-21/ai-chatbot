# Run the demo with Gemma on a Mac

It runs on the processor only, with no graphics card, and nothing you type leaves the Mac. For internal testing.

## What the Mac needs

| | |
|---|---|
| macOS | 13.3 or newer. The voice needs an Apple chip (M1 or newer); an Intel Mac runs everything but the voice |
| Memory | Gemma and the voice together need about 9 GB. With 8 GB the Mac has to swap to disk, so it starts but is slow: close every other app first. 16 GB is comfortable |
| Free disk | 9 GB |
| Internet | about 6 GB to download, the first time only |

The Chatterbox voice is always on. The first time, the chat opens before the voice has finished installing: the screen
shows how far it is, and the voice turns on by itself. If the connection drops, it tries again and carries on. Tap **አዳምጥ** under a reply to hear it, or tick **መልሶችን በድምፅ አንብብ** to hear every reply.
The microphone stays off.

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

It finds the pack in Downloads by itself, zipped or unpacked. If you keep it elsewhere, add its path after `run.sh`.

The command checks the Mac, downloads what is missing and opens the demo in your browser. If the download stops, run
`bash run.sh` again: it carries on where it stopped.

## Every time after that

```bash
cd ~/bank-demo/amharic-assistant
bash run.sh
```

To stop it, press Control and C in the Terminal window. To get the newest code, run `git pull` before `bash run.sh`.

## What to expect

- The first question after a start is slow, because Gemma reads the whole list of answers first. On our 4-core test
  computer it took 20 to 30 seconds. After that a bank question took 1 to 6 seconds and money advice 10 to 30. Your Mac
  may be faster or slower.
- The voice is slow without a graphics card: on our test computer a reply of two or three sentences took about 70 seconds to
  prepare, and longer on a Mac that is short of memory. The button says በመዘጋጀት ላይ… while it works. A reply you have
  heard plays again at once.
- The voice does not hold doubled consonants here, because that needs the speech recognition model, which is off.
- Balances answer at once. They do not use Gemma.
- The two **Testers: grader A** switches above the text box turn that check on and off. See [CLAUDE.md](../CLAUDE.md).

## If something goes wrong

| You see | Do this |
|---|---|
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
