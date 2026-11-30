"""Planner adapters (Adaptive): choose a strategy and sub-queries before any retrieval.

CHAINED sub-queries use the placeholder {bridge}: hop 2's query is unknown until hop 1 has
found the bridge entity, so the plan can only describe its shape. The executor fills it in.
"""

from __future__ import annotations

import json
import re

from ai_chatbot.rag.models import Plan, RAGState, Strategy
from ai_chatbot.rag.ports import Generator

BRIDGE = "{bridge}"


class TrivialPlanner:
    """Baseline: always one retrieval with the question as-is."""

    def plan(self, question: str, state: RAGState) -> Plan:
        return Plan(Strategy.SINGLE, (question,), "baseline: always SINGLE")


# "..., X or Y?"  /  "...: the X or the Y?"
_OR_TAIL = re.compile(r"[,:]\s*(?:the\s+)?(.+?)\s+or\s+(?:the\s+)?(.+?)\s*\??\s*$", re.I)
# "Were/Are/Do ... X and Y <tail>"
_YESNO_AND = re.compile(
    r"^(?:are|were|is|was|do|does|did)\s+(?:both\s+)?(?:the\s+)?(.+?),?\s+and\s+(.+?)"
    r"(?:\s+(?:both|the same|of the same|located|from|belong|described|used|share|contain)\b"
    r"|\s+\w+\s*\?\s*$)",  # or one last word: "Are both Cypress and Ajuga genera?"
    re.I,
)
# "What occupation do X and Y share" / "Where are X and Y located" / "... shared by X and Y?"
_WH_AND = re.compile(r"^(?:what|where|which)\s+(?:\w+\s+)?(?:do|are|was|were|is)\s+"
                     r"(?:(.+?)\s+and\s+(.+?)\s+(?:share|located)\b"
                     r"|shared\s+by\s+(.+?)\s+and\s+(.+?)\s*\?\s*$)", re.I)


class HeuristicPlanner:
    """Rules from the shape of HotpotQA questions. Fallback for the LLM planner, and a baseline
    for it: if the LLM cannot beat ~10 lines of regex at routing, it is not worth its call."""

    def plan(self, question: str, state: RAGState) -> Plan:
        q = question.strip()
        for name, pattern in (("X or Y", _OR_TAIL), ("yes/no X and Y", _YESNO_AND),
                              ("wh- X and Y", _WH_AND)):
            m = pattern.search(q)
            if m:
                x, y = [g for g in m.groups() if g is not None]  # _WH_AND has two alternatives
                return Plan(Strategy.PARALLEL, (x.strip(" ,"), y.strip(" ,")),
                            f"heuristic: comparison ({name})")
        # Default for HotpotQA: assume a bridge. Hop 2 re-asks the question with the bridge
        # entity prepended, which steers retrieval to that entity's paragraph.
        return Plan(Strategy.CHAINED, (q, f"{BRIDGE} {q}"), "heuristic: default bridge")


PLANNER_SYSTEM = """You plan how to search an encyclopedia to answer a question.
Reply with JSON only, no other text:
{"strategy": "SINGLE" | "PARALLEL" | "CHAINED", "sub_queries": [...], "reason": "..."}

- PARALLEL: the question compares or combines two named entities that can each be looked up
  on their own. sub_queries: one short search query per entity.
- CHAINED: the question asks about an entity that is NOT named and must be found first
  (a bridge). sub_queries: first a query that finds the bridge entity, then a query for the
  final fact that contains the placeholder {bridge}.
- SINGLE: one lookup answers it. sub_queries: the question.

Examples:
Q: Were Marie Curie and Albert Einstein born in the same country?
{"strategy": "PARALLEL", "sub_queries": ["Marie Curie birthplace", "Albert Einstein birthplace"], "reason": "compares two named people"}
Q: What university did the director of the film Jaws attend?
{"strategy": "CHAINED", "sub_queries": ["director of the film Jaws", "{bridge} university education"], "reason": "must first find the director"}
Q: When was the Eiffel Tower completed?
{"strategy": "SINGLE", "sub_queries": ["Eiffel Tower completion date"], "reason": "one fact about a named entity"}"""


class PlanError(ValueError):
    pass


def parse_plan(
    reply: str, max_branches: int, max_hops: int, strategy: Strategy | None = None
) -> Plan:
    """Parse and validate an LLM plan. Raises PlanError with a reason the trace can show.

    `strategy`, if given, overrides whatever strategy the LLM wrote (GuidedPlanner).

    The LLM's output is untrusted input: anything not matching the contract is rejected
    rather than repaired, so a bad plan can never reach the executor.
    """
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        raise PlanError("no JSON object")
    try:
        data = json.loads(m[0])
    except json.JSONDecodeError as e:
        raise PlanError(f"invalid JSON: {e.msg}") from e
    if not isinstance(data, dict):
        raise PlanError("JSON is not an object")
    if strategy is None:
        try:
            strategy = Strategy(str(data.get("strategy", "")).strip().lower())
        except ValueError as e:
            raise PlanError(f"unknown strategy {data.get('strategy')!r}") from e
    subs = data.get("sub_queries")
    if not isinstance(subs, list) or not subs or not all(isinstance(s, str) and s.strip()
                                                         for s in subs):
        raise PlanError("sub_queries must be a non-empty list of strings")
    subs = [s.strip() for s in subs]

    if strategy is Strategy.SINGLE:
        subs = subs[:1]
    elif strategy is Strategy.PARALLEL:
        if not 2 <= len(subs) <= max_branches:
            raise PlanError(f"PARALLEL needs 2..{max_branches} sub_queries, got {len(subs)}")
    else:  # CHAINED
        if not 2 <= len(subs) <= max_hops:
            raise PlanError(f"CHAINED needs 2..{max_hops} hops, got {len(subs)}")
        if BRIDGE in subs[0] or not all(BRIDGE in s for s in subs[1:]):
            raise PlanError("CHAINED: only hops after the first may (and must) use {bridge}")
    return Plan(strategy, tuple(subs), f"llm: {str(data.get('reason', ''))[:200]}")


class LLMPlanner:
    """Asks the LLM for a plan; falls back to the heuristic if the reply is unusable."""

    def __init__(self, generator: Generator, max_branches: int, max_hops: int) -> None:
        self.generator = generator
        self.max_branches = max_branches
        self.max_hops = max_hops
        self.fallback = HeuristicPlanner()

    def plan(self, question: str, state: RAGState) -> Plan:
        reply = self.generator.generate(PLANNER_SYSTEM, f"Q: {question}", state)
        try:
            return parse_plan(reply, self.max_branches, self.max_hops)
        except PlanError as e:
            fb = self.fallback.plan(question, state)
            return Plan(fb.strategy, fb.sub_queries, f"fallback ({e}); {fb.reason}")


class GuidedPlanner:
    """Heuristic picks the strategy, the LLM writes the sub-queries for it.

    Phase 5 showed each is good at one half: regex routing agreed with HotpotQA's type on
    196/200 (the LLM: 133/200), while the LLM wrote far better hop queries
    ('director of the film Big Stone Gap' vs. the heuristic's whole-question repeat).
    """

    def __init__(self, generator: Generator, max_branches: int, max_hops: int) -> None:
        self.generator = generator
        self.max_branches = max_branches
        self.max_hops = max_hops
        self.router = HeuristicPlanner()

    def plan(self, question: str, state: RAGState) -> Plan:
        routed = self.router.plan(question, state)
        system = (f"{PLANNER_SYSTEM}\n\nThe strategy for this question is already decided: "
                  f"{routed.strategy.value.upper()}. Use it.")
        reply = self.generator.generate(system, f"Q: {question}", state)
        try:
            p = parse_plan(reply, self.max_branches, self.max_hops, strategy=routed.strategy)
        except PlanError as e:
            return Plan(routed.strategy, routed.sub_queries,
                        f"fallback ({e}); {routed.reason}")
        return Plan(p.strategy, p.sub_queries, f"{routed.reason}; queries by {p.reason}")
