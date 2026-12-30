"""Record sentences in advance as small clips, checking each one by turning it back into text.

    python scripts/record_clips.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR data/clips                        the fixed replies
    python scripts/record_clips.py VOICE_DIR VOICE_BASE_DIR HOHE_DIR private/clips private/documents.json   a bank's answers

Clips of a bank's own documents stay out of this repository. Balances, names and anything the chat model writes are
never recorded. A clip that the recognizer hears too differently is left out, so that sentence is made fresh. Takes are
kept in build/takes; run it again after a change and only new sentences are recorded.
"""

from __future__ import annotations

import json
import re
import multiprocessing
import sys
from pathlib import Path

import record_demo as demo
import soundfile

from bank_assistant import balances, clips, replies, spoken

GOOD = 0.6  # the share of letters the recognizer must hear. Made fresh, the sentence would be no better: this is the best of 3


def fixed() -> list[str]:
    """Every sentence in replies.py with nothing to fill in, and the options that are read out after "did you mean"."""
    held = [v for n, v in vars(replies).items() if n.isupper() and n not in ("SERVICE", "ROWS", "STATUS")]
    texts = [t for v in held for t in (v.values() if isinstance(v, dict) else [v]) if isinstance(t, str) and "{" not in t and t[-1] in "።?!"]
    texts += [replies.account_not_held(name) for _, name, _ in balances._KINDS]
    texts += [f"ይህ ሂሳብ {s} ነው።" for s in replies.STATUS.values()]
    texts += [f"{o.label}።" for o in (*replies.START, replies.SPECIALIST)]
    texts += [part for t in (replies.HEARD_NUMBER, replies.CHECK_NUMBER) for part in re.split(r"(?<=።)\s+", t) if "{" not in part]
    return texts


def documents(file: Path) -> list[str]:
    found = json.loads(file.read_text(encoding="utf-8"))["documents"]
    return [d["text"] for d in found] + [f"{d['title'].rstrip('?')}።" for d in found]


def main() -> None:
    given = [a for a in sys.argv[1:] if a != "--list"]  # --list only shows the sentences
    models, out = given[:3], Path(given[3])
    texts = documents(Path(given[4])) if len(given) > 4 else fixed()
    wanted = list(dict.fromkeys(s for t in texts for s in clips.sentences(spoken.text(t))))
    demo.TAKES.mkdir(parents=True, exist_ok=True)
    todo = [s for s in wanted if not demo.take(s).exists()]
    print(f"{len(todo)} of {len(wanted)} sentences to record", flush=True)
    if "--list" in sys.argv:
        return print("\n".join(wanted))
    if todo:
        with multiprocessing.get_context("spawn").Pool(demo.WORKERS, demo.start, models) as pool:
            pool.map(demo.record, todo, chunksize=1)
    out.mkdir(parents=True, exist_ok=True)
    keep, report = set(), []
    for s in wanted:
        said = json.loads(demo.take(s).with_suffix(".json").read_text(encoding="utf-8"))
        name = f"{clips.name(s, demo.DOUBLED)}.ogg"
        report.append({"clip": name if said["match"] >= GOOD else None, **said})
        if said["match"] >= GOOD:
            keep.add(name)
            wave, rate = soundfile.read(demo.take(s), dtype="float32")
            soundfile.write(out / name, wave, rate, format="OGG", subtype="OPUS")
    for old in out.glob("*.ogg"):
        if old.name not in keep:
            old.unlink()
    index = {"voice": clips.voice_id(Path(models[0])), "clips": report}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in sorted(report, key=lambda r: r["match"])[:15]:
        print("listen to", r["match"], r["text"], "| heard:", r["heard"])
    print(f"{len(keep)} clips, {len(wanted) - len(keep)} left out", flush=True)


if __name__ == "__main__":
    main()
