"""Text to speech with Chatterbox Amharic (gabar-tech/chatterbox-amharic), on the bank's own machine.

The base model is MIT and the Amharic adapter CC BY-SA 4.0. Its loader, amharic_tts.py, is code that
comes with the model, so download the pinned version named in the README. Without a GPU it needs about
seven seconds for each second of speech.
"""

from __future__ import annotations

import importlib.util
import io
import threading
from pathlib import Path


class ChatterboxVoice:
    def __init__(self, model_dir: Path, base_dir: Path, voice: Path | None = None) -> None:
        """`voice` is about ten seconds of the speaker to imitate, recorded with their consent.
        The default is the sample the model's authors ship, from a member of their team."""
        import torch

        spec = importlib.util.spec_from_file_location("amharic_tts", model_dir / "amharic_tts.py")
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self._torch = torch
        self._lock = threading.Lock()  # the model keeps state while it speaks
        self._tts = loader.load_amharic_tts("cuda" if torch.cuda.is_available() else "cpu", model_dir, base_dir)
        self._tts.model.prepare_conditionals(str(voice or model_dir / "demo" / "reference.wav"))

    def speak(self, text: str, seed: int = 7) -> bytes:
        import soundfile

        with self._lock:
            self._torch.manual_seed(seed)
            wave = self._tts.generate(text)
        out = io.BytesIO()
        soundfile.write(out, wave[0].numpy(), self._tts.sr, format="WAV", subtype="PCM_16")
        return out.getvalue()
