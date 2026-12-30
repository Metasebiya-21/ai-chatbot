"""Download what the chat model needs into the private folder. Called by run.sh; standard library and curl only.

    python scripts/get_gemma.py private          Gemma and the program that runs it

get_voice.py uses the lists below for Addis Scribe and the Chatterbox voice.

The private folder holds model.json: the pieces of the model file, in order. A few come from model-start.bin beside it
and the rest are byte ranges of the public Gemma file, so 2.3 GB is downloaded instead of 5. An interrupted download
carries on where it stopped. The model file of an earlier version ends with the same bytes, so those are copied from it.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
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

SCRIBE = ("https://huggingface.co/addisai/addis-scribe-streaming/resolve/1acb8b93c58155709c5831523432a1cb2a0e0ac6/"
          "xbec3714bf3b2/asr/onnx/1120ms/int4b128/")
SPEECH_FILES = [  # folder, address, path, size, SHA-256
    ("scribe", SCRIBE, "tokens.txt", 25807, "2b673612995f890122f5e2ca237a91d87ff4038db643a1fcbe971d81b44c16c7"),
    ("scribe", SCRIBE, "joiner.onnx", 2395318, "ed19f12dcac0bee2e7e454e3ee495a5b931d291dd89a0d5ca37a52913a8d670a"),
    ("scribe", SCRIBE, "decoder.onnx", 7913112, "92bbe2fc616b562914b8f03d90b0cfeb76b937cfd967af9feb442584d848bb53"),
    ("scribe", SCRIBE, "encoder.onnx", 1799292, "f6a06c335c266247c543370061568aa4ca0481f344f6b179ffb85622e19af8f1"),
    ("scribe", SCRIBE, "encoder.onnx.data", 403701504, "fb1f92f670c0e656d987b6376eefc47d645c64321000f950284ab14a8f1cd032"),
]

VOICE = "https://huggingface.co/gabar-tech/chatterbox-amharic/resolve/ddaf3dfe40a094d725f28a45132713a68c23849f/"
VOICE_BASE = "https://huggingface.co/ResembleAI/chatterbox/resolve/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18/"
VOICE_FILES = [  # folder, address, path, size, SHA-256
    ("voice", VOICE, "amharic_text.py", 20007, "cddf06d6a9669acc2c92be334b47113179c9a2524761abcec531f283ed82cd3b"),
    ("voice", VOICE, "amharic_tts.py", 10138, "5efd82e3ee70d6e1190c1802a0521cb4d25a19482331a0d5ab9313e0455a0ce7"),
    ("voice", VOICE, "demo/reference.wav", 469238, "189cfcc336249a91aa9b3dcc788134cb8b6e4e2887a0c4f571e510104a3e880a"),
    ("voice", VOICE, "new_lang_adapter/adapter_config.json", 1262, "4710060bc725f03398de1cda445fce242153db299be259a1a53edaa71798fa7c"),
    ("voice", VOICE, "new_lang_adapter/adapter_model.safetensors", 203365496,
     "ff1fd95a4361a2c04e1df255d96ca1ae36e793d6ef9086b77b05c3054e429ae2"),
    ("voice", VOICE, "tokenizer/extension_report.json", 2894, "7bdb583cd1707ffbe27375a55b0f5fc7f54b8af90713506633a2cfc44b5cf2fb"),
    ("voice", VOICE, "tokenizer/tokenizer.json", 121154, "73df5a438604d5e49b39da328007050b481318f4b41f86062607788b64a2beba"),
    ("voice-base", VOICE_BASE, "conds.pt", 107374, "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e"),
    ("voice-base", VOICE_BASE, "ve.pt", 5698626, "4b16d836bc598509860f6fa068165a8bb5e9ac84f05582dfcf278a5a372879f1"),
    ("voice-base", VOICE_BASE, "s3gen.pt", 1057165844, "9b9ff07e60b20c136e2b1b3d7563a24604e8d2c4c267888d1ee929dd0151d2a3"),
    ("voice-base", VOICE_BASE, "t3_mtl23ls_v3.safetensors", 2143989928,
     "5abca8321ede76f8e61f1cc0d19aea6c946b28871017ce8726f8a69203f05953"),
]


def sha256(path: Path) -> str:
    found = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            found.update(part)
    return found.hexdigest()


def curl(url: str, into: Path, first: int, last: int | None, quiet: bool = False) -> None:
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
            code = subprocess.run(["curl", "-fL", *(["-sS"] if quiet else ["--progress-bar"]), "--speed-limit", "1000", "--speed-time", "60",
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
    *_, tail = recipe["pieces"][-1]
    if model.exists() and model.stat().st_size > tail:
        build_from(model, folder, recipe, part)
        return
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


def build_from(older: Path, folder: Path, recipe: dict, part: Path) -> None:
    """The large last piece from the older model, the small ones from the pack and the public file."""
    print("Making the new version of Gemma from the one that is here", flush=True)
    part.unlink(missing_ok=True)
    *small, (_, _, tail) = recipe["pieces"]
    with open(folder / "model-start.bin", "rb") as own, open(older, "rb") as old:
        for kind, start, length in small:
            if kind == "pack":
                own.seek(start)
                with open(part, "ab") as f:
                    f.write(own.read(length))
            else:
                curl(recipe["url"], part, start, start + length - 1)
        old.seek(-tail, 2)
        with open(part, "ab") as f:
            shutil.copyfileobj(old, f, 1 << 24)
    whole = sha256(part) == recipe["sha256"]
    if whole:
        part.replace(older)
    else:  # not the file it seemed to be: download everything instead
        part.unlink()
        older.unlink()
        get_model(folder)


def get_files(folder: Path, files: list[tuple]) -> None:
    missing = [f for f in files if not (folder / f[0] / f[2]).exists()]
    for name, address, path, size, digest in missing:
        ready = folder / name / path
        part = ready.with_name(ready.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            curl(address + path, part, have, size - 1, quiet=True)
        if sha256(part) != digest:
            part.unlink()
            sys.exit(f"The download of {path} is damaged. Please run the same command again.")
        part.rename(ready)


if __name__ == "__main__":
    get_llama(Path(sys.argv[1]))
    get_model(Path(sys.argv[1]))
