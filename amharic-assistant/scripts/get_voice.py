"""Install the voice while the assistant already runs. Called by run.sh; standard library, uv and curl only.

    python scripts/get_voice.py private PID

It tries again when the connection drops, writes how far it is to private/voice-status, and makes private/voice-ready
when everything is there. The assistant then loads the voice by itself. It stops when the assistant (PID) stops.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from get_gemma import VOICE_FILES, get_voice

TRIES = 60
ROOT = Path(__file__).resolve().parents[1]
# The voice model's own list asks for a watermark package from GitHub's newest code, and for a demo screen and a Chinese
# word splitter that are not used here. The released watermark package is the same one, and smaller to fetch.
OVERRIDES = "resemble-perth==1.0.1\ngradio==6.8.0; sys_platform == 'never'\nspacy-pkuseg; sys_platform == 'never'\n"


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


def progress(folder: Path, status: Path) -> None:
    total = sum(f[3] for f in VOICE_FILES)
    while True:
        have = 0
        for name, _, path, size, _ in VOICE_FILES:
            ready = folder / name / path
            part = ready.with_name(ready.name + ".part")
            have += size if ready.exists() else part.stat().st_size if part.exists() else 0
        if have:
            status.write_text(f"{100 * have // total}%", encoding="utf-8")
        time.sleep(5)


def install(folder: Path) -> None:
    installed = folder / "voice-packages"
    if not installed.exists():
        file = folder / "voice-overrides.txt"
        file.write_text(OVERRIDES, encoding="utf-8")
        subprocess.run(["uv", "pip", "install", "-q", "-e", ".[voice]", "--overrides", str(file)], cwd=ROOT, check=True,
                       env={**os.environ, "UV_HTTP_TIMEOUT": "120"})
        installed.touch()
    get_voice(folder, quiet=True)


def main() -> None:
    folder, pid = Path(sys.argv[1]), int(sys.argv[2])
    if os.getpid() != os.getpgrp():
        os.setpgrp()
    status, ready = folder / "voice-status", folder / "voice-ready"
    status.write_text("0%", encoding="utf-8")
    threading.Thread(target=stop_with, args=(pid,), daemon=True).start()
    threading.Thread(target=progress, args=(folder, status), daemon=True).start()
    for n in range(1, TRIES + 1):
        try:
            install(folder)
        except (subprocess.CalledProcessError, OSError, SystemExit) as e:
            print(f"The voice is not complete yet (try {n}): {e}. Trying again in a moment.", flush=True)
            time.sleep(min(10 * n, 60))
            continue
        ready.touch()
        print("The voice is here. The assistant is loading it now; the listen buttons appear by themselves.", flush=True)
        return
    status.write_text("stopped", encoding="utf-8")
    print("The voice could not be installed. The chat still works. Run the same command again later.", flush=True)


if __name__ == "__main__":
    main()
