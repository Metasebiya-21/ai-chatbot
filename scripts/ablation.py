"""Ablation: run every system on the same 200 questions and compare them.

    uv run python scripts/ablation.py            # run all systems (~2 h on an M1), then report
    uv run python scripts/ablation.py --reuse    # rebuild the report from existing traces

Writes results/ablation.csv and results/ablation.md. Each row is compared with the system it
builds on (not the row above: hybrid was dropped after Phase 3, so corrective builds on the
dense baseline), with a paired bootstrap 95% CI on the EM difference.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import run_system  # noqa: E402

from ai_chatbot.config import settings  # noqa: E402
from ai_chatbot.rag.evaluation import paired_bootstrap_ci  # noqa: E402

# (row label, system name, the system it adds to)
ROWS = [
    ("baseline (dense)", "baseline", None),
    ("+hybrid (BM25 + RRF)", "hybrid", "baseline"),
    ("+corrective (grader, refiner, fallback)", "corrective", "baseline"),
    ("+adaptive (planned queries, retrieval only)", "adaptive", "corrective"),
    ("+branching (parallel / chained, synthesis)", "branching", "adaptive"),
    ("full composite (+verifier, escalation)", "composite", "branching"),
]


def mean(rows: list[dict], key: str, where: str | None = None) -> float:
    sel = [r for r in rows if where is None or r["type"] == where]
    return sum(float(r[key]) for r in sel) / len(sel)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="use existing traces, run nothing")
    args = parser.parse_args()

    runs: dict[str, list[dict]] = {}
    for _, name, _ in ROWS:
        if args.reuse:
            path = settings.results_dir / "traces" / f"{name}.jsonl"
            runs[name] = [json.loads(line) for line in open(path)]
        else:
            runs[name] = run_system(name, settings.top_k)
        runs[name].sort(key=lambda r: r["qid"])  # pair questions across systems

    table = []
    for label, name, base in ROWS:
        rows = runs[name]
        answered = [r for r in rows if not r["abstained"]]
        row = {
            "system": label,
            "recall@5 bridge": mean(rows, "recall", "bridge"),
            "recall@5 comparison": mean(rows, "recall", "comparison"),
            "evidence recall": mean(rows, "evidence_recall"),
            "EM": mean(rows, "em"),
            "F1": mean(rows, "f1"),
            "abstained": mean(rows, "abstained"),
            "EM answered": sum(r["em"] for r in answered) / max(len(answered), 1),
            "LLM calls": mean(rows, "llm_calls"),
            "latency s": mean(rows, "latency_ms") / 1000,
            "vs": base or "",
            "ΔEM": "", "95% CI": "",
        }
        if base:
            assert [r["qid"] for r in runs[base]] == [r["qid"] for r in rows]
            d, lo, hi = paired_bootstrap_ci([r["em"] for r in runs[base]], [r["em"] for r in rows])
            row["ΔEM"], row["95% CI"] = f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"
        table.append(row)

    out = settings.results_dir
    cols = list(table[0])
    with open(out / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: (f"{v:.3f}" if isinstance(v, float) else v) for c, v in r.items()}
                    for r in table)

    def cell(c: str, v: object) -> str:
        if isinstance(v, float):
            return f"{v:.1f}" if c == "latency s" else f"{v:.2f}" if c == "LLM calls" else f"{v:.3f}"
        return str(v)

    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(cell(c, r[c]) for c in cols) + " |" for r in table]
    note = (f"\n\n{len(runs['baseline'])} HotpotQA distractor-dev questions, {settings.llm_model}, "
            f"{settings.embed_model}, k={settings.top_k}. ΔEM: paired difference against the "
            "'vs' system; 95% CI from 2000 paired bootstrap resamples (contains 0 = not "
            "distinguishable from noise). recall@5: gold paragraphs in the top-5 of each planned "
            "query's first retrieval. evidence recall: gold paragraphs in what the LLM finally saw.")
    (out / "ablation.md").write_text("\n".join(md) + note + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
