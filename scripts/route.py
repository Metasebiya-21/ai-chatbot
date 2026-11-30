"""Evaluate planner routing against HotpotQA `type` (comparison -> PARALLEL, bridge -> CHAINED).

    uv run python scripts/route.py

Prints a confusion matrix per planner and the LLM's plan validity rate.
Writes results/routing.json and results/traces/routing_llm.jsonl (every LLM plan).
"""

from __future__ import annotations

import json
from collections import Counter

from tqdm import tqdm

from ai_chatbot.config import settings
from ai_chatbot.rag.data import load_questions
from ai_chatbot.rag.generator import OpenAIGenerator
from ai_chatbot.rag.models import Plan, RAGState, Strategy
from ai_chatbot.rag.planner import HeuristicPlanner, LLMPlanner

EXPECTED = {"comparison": Strategy.PARALLEL, "bridge": Strategy.CHAINED}


def confusion(types: list[str], plans: list[Plan]) -> dict[str, dict[str, int]]:
    c = Counter((t, p.strategy.value) for t, p in zip(types, plans))
    return {t: {s.value: c[(t, s.value)] for s in Strategy} for t in EXPECTED}


def format_confusion(name: str, m: dict[str, dict[str, int]], n: int) -> str:
    agree = sum(m[t][EXPECTED[t].value] for t in m)
    lines = [f"{name}: agreement with HotpotQA type {agree}/{n} = {agree / n:.3f}",
             f"{'true \\ pred':<14}" + "".join(f"{s.value:>10}" for s in Strategy)]
    lines += [f"{t:<14}" + "".join(f"{m[t][s.value]:>10}" for s in Strategy) for t in m]
    return "\n".join(lines)


def main() -> None:
    questions = load_questions(settings.data_dir / "questions.jsonl")
    types = [q["type"] for q in questions]
    generator = OpenAIGenerator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    planners = {"heuristic": HeuristicPlanner(),
                "llm": LLMPlanner(generator, settings.max_branches, settings.max_hops)}

    report = {}
    for name, planner in planners.items():
        plans = [planner.plan(q["question"], RAGState(q["question"], settings.llm_budget))
                 for q in tqdm(questions, desc=name)]
        m = confusion(types, plans)
        print(format_confusion(name, m, len(questions)), "\n")
        report[name] = {"confusion": m}
        if name == "llm":
            fallbacks = Counter(p.reason.split("); ")[0] + ")" for p in plans
                                if p.reason.startswith("fallback"))
            report[name]["valid_rate"] = 1 - sum(fallbacks.values()) / len(plans)
            report[name]["fallback_reasons"] = dict(fallbacks.most_common())
            print(f"llm valid plans: {report[name]['valid_rate']:.3f}; fallbacks: {dict(fallbacks)}")
            with open(settings.results_dir / "traces" / "routing_llm.jsonl", "w") as f:
                for q, p in zip(questions, plans):
                    f.write(json.dumps({"qid": q["qid"], "type": q["type"],
                                        "question": q["question"], "strategy": p.strategy.value,
                                        "sub_queries": p.sub_queries, "reason": p.reason}) + "\n")

    (settings.results_dir / "routing.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
