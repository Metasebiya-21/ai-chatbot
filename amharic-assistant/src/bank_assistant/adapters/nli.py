"""Grader B without the chat model: a small model that only says whether one text follows from another (NLI).

Tested with bge-m3-zeroshot-v2.0-c in 8 bits, which reads Amharic: 0.05 s for a short answer on four CPU cores, about
1.1 GB of memory at most. On version 6's own money advice, sentence by sentence, it kept 58 of 64 answers that stay within
the entry and let 0 of 38 others through (the chat model: 64 and 4). The folder holds model.onnx and tokenizer.json. Nothing leaves this computer.
"""

from __future__ import annotations

import re
from pathlib import Path

HOLDS = 0.5  # the model's own middle; not tuned on the test questions
_LONGEST = 1024  # tokens
_END = re.compile(r"(?<=[።!?፧])\s+")


class NliChecker:
    def __init__(self, folder: Path, by_sentence: bool = True, threads: int = 4) -> None:
        import numpy
        import onnxruntime
        from tokenizers import Tokenizer

        self._numpy, self.by_sentence = numpy, by_sentence
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(_LONGEST, strategy="only_first")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._model = onnxruntime.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self._inputs = [i.name for i in self._model.get_inputs()]

    def follows(self, statement: str, text: str) -> float:
        """How sure the model is that the text says this, from 0 to 1."""
        np, e = self._numpy, self._tokenizer.encode(text, statement)
        given = {"input_ids": e.ids, "attention_mask": e.attention_mask, "token_type_ids": e.type_ids}
        scores = self._model.run(None, {n: np.array([given[n]], dtype=np.int64) for n in self._inputs})[0][0].astype(float)
        scores = np.exp(scores - scores.max())
        return float(scores[0] / scores.sum())  # the first label is "entailment"

    def holds(self, answer: str, text: str) -> float:
        """The score of the answer, or 0 below HOLDS. By sentence, the weakest one counts."""
        parts = [p for p in _END.split(answer.strip()) if p] if self.by_sentence else [answer]
        score = min((self.follows(p, text) for p in parts), default=0.0)
        return score if score >= HOLDS else 0.0
