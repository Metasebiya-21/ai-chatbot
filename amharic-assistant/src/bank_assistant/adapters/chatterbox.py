"""Text to speech with Chatterbox Amharic (gabar-tech/chatterbox-amharic), on the bank's own machine.

The base model is MIT and the Amharic adapter CC BY-SA 4.0. Its loader, amharic_tts.py, is code that
comes with the model, so download the pinned version named in the README. Without a GPU it needs about
seven seconds for each second of speech.

The model was not trained on the mark for doubled consonants. For words marked with ፟ this makes the speech once, finds
each marked consonant in it with the speech recognizer, repeats the sound there for 80 ms, and makes the
wave again. Writing the letter twice was tried first and added extra syllables.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib.util
import io
import sys
import threading
from pathlib import Path

from bank_assistant import gemination, turns
from bank_assistant.clips import GAP, RATE, sentences

TOKEN = 960  # samples in one speech token, 40 ms
HOLD = 2  # extra tokens for a doubled consonant
TRIES = 3


class ChatterboxVoice:
    def __init__(self, model_dir: Path, base_dir: Path, sample: Path | None = None,
                 aligner=None, doubled: dict[str, str] | None = None) -> None:
        """`sample` is about ten seconds of the speaker to imitate, recorded with their consent. The
        default is the one the model's authors ship, from a member of their team. `aligner` needs
        `letter_times`, as HoheSpeech has; without it, or without `doubled` words, nothing is held."""
        import torch

        spec = importlib.util.spec_from_file_location("amharic_tts", model_dir / "amharic_tts.py")
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        sys.modules.setdefault("spacy_pkuseg", None)  # used for Chinese only, and it downloads a model when it starts
        self._torch, self._aligner, self._doubled = torch, aligner, doubled or {}
        self._lock = threading.Lock()  # the model keeps state while it speaks
        self._tts = loader.load_amharic_tts("cuda" if torch.cuda.is_available() else "cpu", model_dir, base_dir)
        self._tts.model.prepare_conditionals(str(sample or model_dir / "demo" / "reference.wav"))
        s3gen = self._tts.model.s3gen
        # These only listen to the sample, which is done. Letting go of them frees about 500 MB.
        s3gen.tokenizer = torch.nn.Linear(1, 1, device=s3gen.device)  # the model reads its device from here
        s3gen.speaker_encoder = None
        self._vocode = s3gen.inference
        s3gen.inference = self._remember_tokens
        self._sample = self._tts.model.t3.inference
        if not torch.cuda.is_available():  # on one processor the answers go first (turns.py)
            # Each layer, not only each step: reading a long sentence or making the wave is one step of many seconds.
            for part in (self._tts.model.t3, s3gen):
                for layer in part.modules():
                    if not any(True for _ in layer.children()) and any(True for _ in layer.parameters(recurse=False)):
                        layer.register_forward_pre_hook(turns.give_way)
        self._tts.model.t3.inference = self._sample_within_limit
        if sys.platform == "linux":  # loading leaves about 600 MB that is free but still held; on a Mac there is no such call
            gc.collect()
            with contextlib.suppress(OSError, AttributeError):
                ctypes.CDLL("libc.so.6").malloc_trim(0)

    def _sample_within_limit(self, **kwargs):
        """The model sometimes talks on after a short sentence, up to 40 seconds. Normal speech is about 2 tokens a letter."""
        return self._sample(**{**kwargs, "max_new_tokens": self._limit})

    def _remember_tokens(self, speech_tokens, **kwargs):
        self._tokens = speech_tokens
        return self._vocode(speech_tokens=speech_tokens, **kwargs)

    def speak(self, text: str, seed: int = 7) -> bytes:
        import numpy as np
        import soundfile

        parts = []
        turns.wait_for_quiet()
        with self._lock:
            for sentence in sentences(gemination.mark(text, self._doubled)):
                parts += [self._sentence(sentence, seed), np.zeros(GAP, dtype="float32")]
        out = io.BytesIO()
        soundfile.write(out, np.concatenate(parts[:-1]), RATE, format="WAV", subtype="PCM_16")
        return out.getvalue()

    def _sentence(self, marked: str, seed: int):
        plain, held = gemination.split(marked)
        self._limit = 25 + 5 * len(plain)
        for seed in range(seed, seed + TRIES):
            self._torch.manual_seed(seed)
            wave = self._tts.generate(plain)[0].numpy().astype("float32")
            if len(self._tokens) < self._limit - 5:  # it stopped by itself
                break
        if not held or self._aligner is None:
            return wave
        places = self._places(wave, plain, held)
        tokens = [t for i, t in enumerate(self._tokens.tolist()) for _ in range(1 + HOLD * (i in places))]
        model = self._tts.model
        self._torch.manual_seed(seed)
        with self._torch.inference_mode():
            longer, _ = self._vocode(speech_tokens=self._torch.tensor(tokens, device=self._tokens.device),
                                     ref_dict=model.conds.gen)
        longer = longer.squeeze(0).cpu().numpy()[: (len(tokens) - 1) * TOKEN]  # the last token is noise
        return model.watermarker.apply_watermark(longer, sample_rate=RATE).astype("float32")

    def _places(self, wave, plain: str, held: list[int]) -> set[int]:
        """The speech token at the quietest moment between the vowel before each letter and its own."""
        import torchaudio

        torch = self._torch
        samples = torch.tensor(wave)
        try:
            times = self._aligner.letter_times(torchaudio.functional.resample(samples, RATE, 16_000).numpy(), plain)
        except RuntimeError:  # the speech is shorter than its letters, so words are missing: nothing can be found in it
            return set()
        step = TOKEN // 8
        power = torch.stft(samples, 1024, step, 480, torch.hann_window(480), return_complex=True).abs() ** 2
        hertz = torch.linspace(0, RATE / 2, power.shape[0])
        vowel = power[(hertz > 400) & (hertz < 3000)].sum(0)  # loud in vowels, quiet in every consonant
        found = set()
        for i in held:
            if i not in times or i - 1 not in times:
                continue
            start = int(times[i - 1] * RATE / step) + 4
            end = max(int((times[i] * RATE + TOKEN) / step) + 4, start + 8)
            if len(window := vowel[start:end]):
                found.add((start + int(window.argmin())) // 8)
        return found
