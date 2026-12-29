"""Speech to text with Addis Scribe (addisai/addis-scribe-streaming), on this machine, without a GPU.

This is the authors' own small version of the open model: 4-bit, 416 MB, run by sherpa-onnx without PyTorch. It loads in
about a second and takes about 400 MB, so it is loaded for the first recording and let go when the microphone rests.
"""

from __future__ import annotations

import io
import threading
import wave
from pathlib import Path

from bank_assistant.models import Transcript

RATE = 16_000
BEFORE, AFTER = RATE * 3 // 10, RATE * 3 // 2  # silence around the speech: without it the first and last words are lost
REST = 180  # seconds without a recording before the model is let go


class ScribeSpeech:
    def __init__(self, model_dir: Path, rest: float = REST) -> None:
        import numpy
        import sherpa_onnx

        self._np, self._sherpa = numpy, sherpa_onnx
        self._dir, self._rest = model_dir, rest
        self._lock = threading.Lock()  # one recording at a time
        self._model = self._timer = None

    def _load(self):
        name = lambda n: str(self._dir / n)
        return self._sherpa.OnlineRecognizer.from_transducer(
            tokens=name("tokens.txt"), encoder=name("encoder.onnx"), decoder=name("decoder.onnx"), joiner=name("joiner.onnx"),
            num_threads=4, sample_rate=RATE, feature_dim=128, decoding_method="greedy_search")

    def _let_go(self) -> None:
        with self._lock:
            self._model = None

    def transcribe(self, wav: bytes) -> Transcript:
        np = self._np
        try:
            with wave.open(io.BytesIO(wav)) as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError("expected 16 kHz mono 16-bit WAV")
                samples = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768
        except (wave.Error, EOFError) as e:
            raise ValueError("not a WAV file") from e
        if len(samples) < RATE // 10:
            return Transcript("")
        with self._lock:
            if self._timer:
                self._timer.cancel()
            self._model = model = self._model or self._load()
            stream = model.create_stream()
            stream.accept_waveform(RATE, np.concatenate([np.zeros(BEFORE, "float32"), samples, np.zeros(AFTER, "float32")]))
            stream.input_finished()
            while model.is_ready(stream):
                model.decode_stream(stream)
            text = model.get_result(stream)
            self._timer = threading.Timer(self._rest, self._let_go)
            self._timer.daemon = True
            self._timer.start()
        return Transcript(" ".join(text.split()))  # the model gives no confidence
