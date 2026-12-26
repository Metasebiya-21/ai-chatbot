"""Record the static demo's voice, checking every clip by turning it back into text with Hohe.

    python scripts/record_demo.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR OUT_DIR

Not run in full yet, and scripts/build_demo.py does not use the clips yet. A sentence is made up to three times and the take closest to
its text is kept.
"""
from __future__ import annotations

import difflib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import soundfile
import torch
import torchaudio

from bank_assistant import spoken
from bank_assistant.adapters.audit import MemoryAudit
from bank_assistant.adapters.chatterbox import ChatterboxVoice
from bank_assistant.adapters.demo_bank import DemoBank
from bank_assistant.adapters.hohe import HoheSpeech
from bank_assistant.amharic import fold
from bank_assistant.build import build_assistant
from bank_assistant.models import Session
from bank_assistant.wire import to_json

voice_dir, base_dir, hohe_dir, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
data = ROOT / "data"
page = (ROOT / "src/bank_assistant/web/index.html").read_text(encoding="utf-8")
tried = re.findall(r"'([^']*[\u1200-\u137f][^']*)'", page.split("const TRY = [")[1].split("];")[0])
assistant = build_assistant(data, DemoBank(data / "demo_bank.json"), MemoryAudit())
ask = lambda who, text: assistant.handle(Session("demo", who), text)
replies = [ask("selam", t) for t in tried if t != "የቁጠባውስ?"] + [ask("selam", "የቁጠባ ሂሳቤ ቀሪ ስንት ነው?")]
replies += [ask(who, "ቀሪ ሂሳቤ ስንት ነው?") for who in ("dawit", "hana", "yonas")]

torch.set_num_threads(4)
voice, hohe = ChatterboxVoice(voice_dir, base_dir), HoheSpeech(hohe_dir)
letters = lambda t: fold(t).replace(" ", "")
made: dict[str, np.ndarray] = {}
report = []


def record(sentence: str) -> np.ndarray:
    if sentence not in made:
        best = (-1.0, None, "")
        for seed in (7, 21, 99):
            wave, rate = soundfile.read(io.BytesIO(voice.speak(sentence, seed)), dtype="float32")
            wav = io.BytesIO()
            soundfile.write(wav, torchaudio.functional.resample(torch.tensor(wave), rate, 16_000).numpy(), 16_000, format="WAV")
            heard = hohe.transcribe(wav.getvalue()).text
            match = difflib.SequenceMatcher(None, letters(sentence), letters(heard), autojunk=False).ratio()
            best = max(best, (match, wave, heard), key=lambda b: b[0])
            if match > 0.985:
                break
        made[sentence] = best[1]
        report.append({"text": sentence, "heard": best[2], "match": round(best[0], 3)})
        print(report[-1], flush=True)
    return made[sentence]


index = {}
for r in replies:
    j = to_json(r)
    key = "|".join([j["text"], *(a["number"] + a["balance"] for a in j["accounts"])])
    if key in index:
        continue
    parts = [record(s.strip()) for s in re.findall(r"[^።?]+[።?]?", spoken.reply(r)) if s.strip()]
    gap = np.zeros(int(0.25 * 24_000), dtype="float32")
    name = f"{len(index) + 1:02d}.mp3"
    soundfile.write(out / "take.wav", np.concatenate([x for p in parts for x in (p, gap)]), 24_000)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out / "take.wav", "-b:a", "64k", out / name], check=True)
    index[key] = name
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
(out / "take.wav").unlink()
(out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
