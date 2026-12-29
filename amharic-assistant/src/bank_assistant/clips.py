"""Sentences recorded in advance, so the fixed ones are heard at once instead of after a minute.

A clip belongs to one exact sentence as it is said, numbers already in words, and to one voice: its name is a hash of
that sentence with its doubled consonants marked, and index.json names the voice. So a changed sentence never plays an
old clip; it is made fresh until it is recorded again (scripts/record_clips.py).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

from bank_assistant import gemination

RATE = 24_000
GAP = RATE * 3 // 20  # between sentences


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^።?]+[።?]?", text) if s.strip()]


def name(sentence: str, doubled: dict[str, str]) -> str:
    return hashlib.sha256(gemination.mark(sentence, doubled).encode()).hexdigest()[:16]


def voice_id(model_dir: Path) -> str:
    """Another voice, such as a newly trained one, must not be mixed with clips of the old one."""
    with open(model_dir / "new_lang_adapter" / "adapter_model.safetensors", "rb") as f:
        return hashlib.sha256(f.read(1 << 22)).hexdigest()[:16]


class ClipVoice:
    """Plays the clip of each sentence that has one, and lets the voice model make the others."""

    def __init__(self, voice, folders: list[Path], doubled: dict[str, str], voice_name: str) -> None:
        self._voice, self._doubled = voice, doubled
        self._clips: dict[str, Path] = {}
        for folder in folders:
            index = folder / "index.json"
            if index.exists() and json.loads(index.read_text(encoding="utf-8")).get("voice") == voice_name:
                self._clips |= {f.stem: f for f in folder.glob("*.ogg")}

    def speak(self, text: str) -> bytes:
        import numpy as np
        import soundfile

        parts, fresh = [], []
        for sentence in sentences(text):
            clip = self._clips.get(name(sentence, self._doubled))
            if clip is None:
                fresh.append(sentence)  # neighbours are made in one go
                continue
            parts += [*self._make(fresh), soundfile.read(clip, dtype="float32")[0]]
            fresh = []
        parts += self._make(fresh)
        gap = np.zeros(GAP, dtype="float32")
        out = io.BytesIO()
        soundfile.write(out, np.concatenate([x for p in parts for x in (p, gap)][:-1]), RATE, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def _make(self, fresh: list[str]) -> list:
        import soundfile
        return [soundfile.read(io.BytesIO(self._voice.speak(" ".join(fresh))), dtype="float32")[0]] if fresh else []
