"""Record the static demo's voice into demo/voice, checking every sentence by turning it back into text.

    python scripts/record_demo.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR

Then run scripts/build_demo.py. A sentence is made up to three times and the take whose text is closest
is kept; report.json lists what was heard. Replies that were not recorded have no listen button in the
demo. Sentences already in build/takes are not made again: delete that folder after changing the voice.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import multiprocessing
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import soundfile

from bank_assistant import gemination, spoken
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.amharic import fold
from bank_assistant.build import build_assistant
from bank_assistant.models import Session
from bank_assistant.wire import to_json

DATA, OUT, TAKES = ROOT / "data", ROOT / "demo" / "voice", ROOT / "build" / "takes"
WORKERS, RATE = int(os.getenv("RECORD_WORKERS", "2")), 24_000  # each needs about 8 GB of memory
DOUBLED = gemination.load(DATA / "gemination.json")


def demo_replies() -> list:
    page = (ROOT / "src/bank_assistant/web/index.html").read_text(encoding="utf-8")
    tried = re.findall(r"'([^']*[\u1200-\u137f][^']*)'", page.split("const TRY = [")[1].split("];")[0])
    assistant = build_assistant(DATA, DemoBank(DATA / "demo_bank.json"), MemoryAudit())
    asked = [("selam", t) for t in tried if t != "የቁጠባውስ?"] + [("selam", "የቁጠባ ሂሳቤ ቀሪ ስንት ነው?")]
    asked += [(who, "ቀሪ ሂሳቤ ስንት ነው?") for who in ("dawit", "hana", "yonas")]
    return [assistant.handle(Session("demo", who), text) for who, text in asked]


def sentences(reply) -> list[str]:
    return [s.strip() for s in re.findall(r"[^።?]+[።?]?", spoken.reply(reply)) if s.strip()]


def take(sentence: str) -> Path:
    """The name changes with the marks, so editing data/gemination.json records those sentences again."""
    marked = gemination.mark(sentence, DOUBLED)
    return TAKES / f"{hashlib.sha256(marked.encode()).hexdigest()[:16]}.wav"


def start(voice_dir: str, base_dir: str, hohe_dir: str) -> None:
    global voice, hohe
    import torch

    from bank_assistant.adapters.chatterbox import ChatterboxVoice
    from bank_assistant.adapters.hohe import HoheSpeech

    torch.set_num_threads(max(1, multiprocessing.cpu_count() // WORKERS))
    hohe = HoheSpeech(Path(hohe_dir))
    voice = ChatterboxVoice(Path(voice_dir), Path(base_dir), aligner=hohe, doubled=DOUBLED)
    processor = Path("/proc/cpuinfo")
    if processor.exists() and "amx_bf16" in processor.read_text():
        _half_precision(voice._tts.model)


def _half_precision(model) -> None:
    """16-bit numbers in the two slow parts. On a processor made for them, a sentence takes a third less time."""
    import torch

    small = torch.bfloat16
    sampler = model.t3.tfmr.to(small)
    sample, estimator = sampler.forward, model.s3gen.flow.decoder.estimator
    draw = estimator.forward

    def sampled(*args, inputs_embeds, **options):
        out = sample(*args, inputs_embeds=inputs_embeds.to(small), **options)
        out.hidden_states = (*out.hidden_states[:-1], out.hidden_states[-1].float())
        return out

    def drawn(*args, **options):
        with torch.autocast("cpu", dtype=small):
            return draw(*args, **options).float()

    sampler.forward, estimator.forward = sampled, drawn


def record(sentence: str) -> None:
    import torch
    import torchaudio

    letters = lambda t: fold(t).replace(" ", "")
    best = (-1.0, b"", "")
    for seed in (7, 21, 99):
        wav = voice.speak(sentence, seed)
        samples, _ = soundfile.read(io.BytesIO(wav), dtype="float32")
        heard_wav = io.BytesIO()
        soundfile.write(heard_wav, torchaudio.functional.resample(torch.tensor(samples), RATE, 16_000).numpy(), 16_000, format="WAV")
        heard = hohe.transcribe(heard_wav.getvalue()).text
        match = difflib.SequenceMatcher(None, letters(sentence), letters(heard), autojunk=False).ratio()
        best = max(best, (match, wav, heard), key=lambda b: b[0])
        if match >= 0.9:  # the recognizer itself gets a letter or two wrong
            break
    said = {"text": gemination.mark(sentence, DOUBLED), "heard": best[2], "match": round(best[0], 3)}
    take(sentence).with_suffix(".json").write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
    take(sentence).write_bytes(best[1])
    print(said, flush=True)


if __name__ == "__main__":
    replies = demo_replies()
    wanted = list(dict.fromkeys(s for r in replies for s in sentences(r)))
    TAKES.mkdir(parents=True, exist_ok=True)
    if todo := [s for s in wanted if not take(s).exists()]:
        print(f"{len(todo)} of {len(wanted)} sentences to record", flush=True)
        with multiprocessing.get_context("spawn").Pool(WORKERS, start, sys.argv[1:4]) as pool:
            pool.map(record, todo, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.mp3"):
        old.unlink()
    index: dict[str, str] = {}
    gap = np.zeros(RATE // 4, dtype="float32")
    for r in replies:
        j = to_json(r)
        key = "|".join([j["text"], *(a["number"] + a["balance"] for a in j["accounts"])])
        if key in index:
            continue
        index[key] = f"{len(index) + 1:02d}.mp3"
        parts = [x for s in sentences(r) for x in (soundfile.read(take(s), dtype="float32")[0], gap)]
        soundfile.write(TAKES / "joined.wav", np.concatenate(parts), RATE)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", TAKES / "joined.wav", "-b:a", "64k", OUT / index[key]], check=True)
    report = [json.loads(take(s).with_suffix(".json").read_text(encoding="utf-8")) for s in wanted]
    write = lambda name, data: (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    write("index.json", index), write("report.json", report)
