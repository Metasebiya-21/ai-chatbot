"""Doubled consonants (gemination). Amharic tells words apart by them but does not write them: አለ is
"he said" with a short l and "there is" with a long one. data/gemination.json marks the words the
assistant says, using the Ethiopic mark ፟ after the letter whose consonant is long.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MARK = "\u135f"
_WORD = re.compile(r"[\u1200-\u135a]+")


def load(path: Path) -> dict[str, str]:
    """Plain word -> marked word."""
    marked = json.loads(path.read_text(encoding="utf-8"))["words"]
    return {w.replace(MARK, ""): w for w in marked}


def mark(text: str, words: dict[str, str]) -> str:
    return _WORD.sub(lambda m: words.get(m[0], m[0]), text)


def split(marked: str) -> tuple[str, list[int]]:
    """The plain text, and the places in it of the letters to hold."""
    plain, held = [], []
    for c in marked:
        if c == MARK:
            held.append(len(plain) - 1)
        else:
            plain.append(c)
    return "".join(plain), held
