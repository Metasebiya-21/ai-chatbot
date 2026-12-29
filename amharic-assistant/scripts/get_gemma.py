"""Download what the chat model needs into the private folder. Called by run.sh; standard library and curl only.

    python scripts/get_gemma.py private

The private folder holds model.json: the pieces of the model file, in order. A few come from model-start.bin beside it
and the rest are byte ranges of the public Gemma file, so 2.3 GB is downloaded instead of 5. An interrupted download
carries on where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUILD = "b12977"
LLAMA = {  # official llama.cpp builds: name -> SHA-256
    "macos-arm64": "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
    "macos-x64": "3c8fd1a9910907f13bb47481499222bad2ad47d23772347cb1c16663ace83a0f",
    "ubuntu-x64": "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b",
}


def sha256(path: Path) -> str:
    found = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            found.update(part)
    return found.hexdigest()


def curl(url: str, into: Path, first: int, last: int | None) -> None:
    """Add bytes first..last of url to the end of a file, going on from what arrived when the connection drops."""
    start = into.stat().st_size if into.exists() else 0
    for attempt in range(6):
        done = (into.stat().st_size if into.exists() else 0) - start
        if last is not None and done == last - first + 1:
            return
        wanted = [] if last is None else ["--range", f"{first + done}-{last}"]
        with open(into, "ab") as f:
            if last is None:
                f.truncate(0)
            code = subprocess.run(["curl", "-fL", "--progress-bar", "--speed-limit", "1000", "--speed-time", "60",
                                   *wanted, url], stdout=f).returncode
        if code == 0 and (last is None or into.stat().st_size - start == last - first + 1):
            return
        time.sleep(2 * (attempt + 1))
    sys.exit("The download did not finish. Check the internet connection and run the same command again: it carries on "
             "from here.")


def get_llama(folder: Path) -> None:
    if (folder / "llama" / "ready").exists():
        return
    name = ("macos-" + ("arm64" if platform.machine() == "arm64" else "x64")) if sys.platform == "darwin" else "ubuntu-x64"
    packed = folder / "llama.tar.gz"
    print("Downloading llama.cpp, the program that runs Gemma (about 15 MB)", flush=True)
    curl(f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-{name}.tar.gz", packed, 0, None)
    if sha256(packed) != LLAMA[name]:
        packed.unlink()
        sys.exit("The llama.cpp download is damaged. Please run the same command again.")
    with tarfile.open(packed) as t:
        t.extractall(folder / "llama", filter="data")
    packed.unlink()
    (folder / "llama" / "ready").touch()


def get_model(folder: Path) -> None:
    model = folder / "app" / "brain" / "gemma-amharic.gguf"
    recipe = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if model.exists() and model.stat().st_size == recipe["size"]:
        return
    part, have = folder / "gemma.part", 0
    size = part.stat().st_size if part.exists() else 0
    print(f"Downloading Gemma: {(recipe['size'] - size) / 1e9:.1f} GB to go, once only", flush=True)
    with open(folder / "model-start.bin", "rb") as own:
        for kind, start, length in recipe["pieces"]:
            size = part.stat().st_size if part.exists() else 0
            skip = min(max(size - have, 0), length)  # already here from an earlier run
            have += length
            if skip == length:
                continue
            if kind == "pack":
                own.seek(start + skip)
                with open(part, "ab") as f:
                    f.write(own.read(length - skip))
            else:
                curl(recipe["url"], part, start + skip, start + length - 1)
    print("Checking the file", flush=True)
    if sha256(part) != recipe["sha256"]:
        part.unlink()
        sys.exit("The Gemma download is damaged. Please run the same command again.")
    part.rename(model)


if __name__ == "__main__":
    get_llama(Path(sys.argv[1]))
    get_model(Path(sys.argv[1]))
