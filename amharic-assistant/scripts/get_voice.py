"""Install the microphone and the voice while the assistant already runs. Called by run.sh; standard library, uv and curl only.

    python scripts/get_voice.py private PID speech voice

It tries again when the connection drops, writes how far it is to private/voice-status, and makes private/voice-ready
when everything is there (speech-status and speech-ready for the microphone). The assistant then loads it by itself. It stops when the assistant (PID) stops.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from get_gemma import SPEECH_FILES, VOICE_FILES, get_files

TRIES = 60
ROOT = Path(__file__).resolve().parents[1]
# The voice model's own list asks for a watermark package from GitHub's newest code, and for a demo screen and a Chinese
# word splitter that are not used here. The released watermark package is the same one, and smaller to fetch.
OVERRIDES = "resemble-perth==1.0.1\ngradio==6.8.0; sys_platform == 'never'\nspacy-pkuseg; sys_platform == 'never'\n"
PARTS = {"speech": ("listen", SPEECH_FILES, ""), "voice": ("voice", VOICE_FILES, OVERRIDES)}  # extra, files, overrides


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def stop_with(pid: int) -> None:
    while alive(pid):
        time.sleep(2)
    os.killpg(0, signal.SIGKILL)  # this script and the download it started, so that two never write the same file


def progress(folder: Path, files: list[tuple], status: Path, done: threading.Event) -> None:
    total = sum(f[3] for f in files)
    while not done.is_set():
        have = 0
        for name, _, path, size, _ in files:
            ready = folder / name / path
            part = ready.with_name(ready.name + ".part")
            have += size if ready.exists() else part.stat().st_size if part.exists() else 0
        if have:
            status.write_text(f"{100 * have // total}%", encoding="utf-8")
        done.wait(5)


def install(folder: Path, name: str, status: Path) -> None:
    extra, files, overrides = PARTS[name]
    installed = folder / f"{name}-packages"
    if not installed.exists():
        status.write_text("getting its programs first", encoding="utf-8")
        file = folder / f"{name}-overrides.txt"
        file.write_text(overrides, encoding="utf-8")
        subprocess.run(["uv", "pip", "install", "-q", "-e", f".[{extra}]", "--overrides", str(file)], cwd=ROOT, check=True,
                       env={**os.environ, "UV_HTTP_TIMEOUT": "120"})
        installed.touch()
    done = threading.Event()
    threading.Thread(target=progress, args=(folder, files, status, done), daemon=True).start()
    try:
        get_files(folder, files)
    finally:
        done.set()


def bring(folder: Path, name: str) -> None:
    status, ready = folder / f"{name}-status", folder / f"{name}-ready"
    what = "microphone" if name == "speech" else "voice"
    for n in range(1, TRIES + 1):
        try:
            install(folder, name, status)
        except (subprocess.CalledProcessError, OSError, SystemExit) as e:
            print(f"The {what} is not complete yet (try {n}): {e}. Trying again in a moment.", flush=True)
            time.sleep(min(10 * n, 60))
            continue
        ready.touch()
        print(f"The {what} is here. It turns on by itself in the browser.", flush=True)
        return
    status.write_text("stopped", encoding="utf-8")
    print(f"The {what} could not be installed. The chat still works. Run the same command again later.", flush=True)


def main() -> None:
    folder, pid = Path(sys.argv[1]), int(sys.argv[2])
    if os.getpid() != os.getpgrp():
        os.setpgrp()
    threading.Thread(target=stop_with, args=(pid,), daemon=True).start()
    for name in sys.argv[3:]:
        bring(folder, name)


if __name__ == "__main__":
    main()
