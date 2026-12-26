"""Speech to text with Hohe (snapwre/hohe-asr-amharic), offline, on the bank's own machine.

The choice between Hohe and Addis Scribe waits for the recordings test. To switch, write another
class with `transcribe` and name it in bank_assistant/api/app.py.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from bank_assistant.models import Transcript


class HoheSpeech:
    def __init__(self, model_dir: Path) -> None:
        import torch
        from pyctcdecode import build_ctcdecoder
        from transformers import AutoModelForCTC, AutoProcessor

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(model_dir)
        self._model = AutoModelForCTC.from_pretrained(model_dir).eval().to(self._device)
        lm = json.loads((model_dir / "lm" / "decoder.json").read_text())
        tokenizer = self._processor.tokenizer
        vocab = tokenizer.get_vocab()
        labels = [""] * (max(vocab.values()) + 1)
        for token, i in vocab.items():
            labels[i] = " " if token == "|" else ("" if i == tokenizer.pad_token_id else token)
        self._decoder = build_ctcdecoder(labels, str(model_dir / "lm" / "am-5gram.bin"),
                                         alpha=lm["alpha"], beta=lm["beta"])

    def letter_times(self, audio, text: str) -> dict[int, float]:
        """Seconds at which each letter of `text` is heard in 16 kHz mono samples that say it."""
        from torchaudio.functional import forced_align, merge_tokens

        tokenizer = self._processor.tokenizer
        vocab, blank = tokenizer.get_vocab(), tokenizer.pad_token_id
        known = [(i, vocab["|" if c == " " else c]) for i, c in enumerate(text) if ("|" if c == " " else c) in vocab]
        inputs = self._processor(audio, sampling_rate=16_000, return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            scores = self._model(**inputs).logits.float().log_softmax(-1).cpu()
        path, score = forced_align(scores, self._torch.tensor([[t for _, t in known]]), blank=blank)
        spans = merge_tokens(path[0], score[0].exp(), blank=blank)
        frame = len(audio) / 16_000 / scores.shape[1]
        return {i: span.start * frame for (i, _), span in zip(known, spans, strict=True)}

    def transcribe(self, wav: bytes) -> Transcript:
        import soundfile

        audio, rate = soundfile.read(io.BytesIO(wav), dtype="float32")
        if rate != 16_000 or audio.ndim != 1:
            raise ValueError("expected 16 kHz mono WAV")
        inputs = self._processor(audio, sampling_rate=rate, return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            logits = self._model(**inputs).logits[0].float().cpu().numpy()
        text = self._decoder.decode(logits).replace("[AMH]", " ")
        return Transcript(" ".join(text.split()))  # no confidence: Hohe does not document one
