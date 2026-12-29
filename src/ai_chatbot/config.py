"""Settings read from the environment / `.env`. Every model name and limit lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # LLM (any OpenAI-compatible endpoint; by default Gemma as amharic-assistant/run.sh starts it)
    llm_base_url: str = _env("LLM_BASE_URL", "http://localhost:8766/v1")
    llm_api_key: str = _env("LLM_API_KEY", "local")  # a local server ignores it, the client requires one
    llm_model: str = _env("LLM_MODEL", "gemma-v6")

    # Retrieval models
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    # bge was trained with this prefix on queries only (not passages); omitting it costs recall.
    embed_query_instruction: str = _env(
        "EMBED_QUERY_INSTRUCTION", "Represent this sentence for searching relevant passages: "
    )
    cross_encoder_model: str = _env("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli_model: str = _env("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")

    # Grader thresholds, from scripts/calibrate.py (results/calibration.json)
    grader_lower: float = float(_env("GRADER_LOWER", "0.0025"))  # per doc: keeps 95% of gold
    grader_upper: float = float(_env("GRADER_UPPER", "0.8504"))  # per branch: best doc >= this

    # Verifier: min P(entailment) for an answer to count as grounded (scripts/calibrate_verifier.py)
    verifier_threshold: float = float(_env("VERIFIER_THRESHOLD", "0.006"))

    # Limits
    top_k: int = int(_env("TOP_K", "5"))
    max_hops: int = int(_env("MAX_HOPS", "3"))
    max_branches: int = int(_env("MAX_BRANCHES", "4"))
    max_corrective_retries: int = int(_env("MAX_CORRECTIVE_RETRIES", "2"))
    llm_budget: int = int(_env("LLM_BUDGET", "12"))

    # Which system the API serves (any name in ai_chatbot.systems.SYSTEMS). The ablation found
    # "baseline" equally accurate and ~5x faster; "composite" abstains instead of guessing.
    api_system: str = _env("API_SYSTEM", "composite")

    # Paths
    data_dir: Path = Path(_env("DATA_DIR", str(ROOT / "data")))
    results_dir: Path = Path(_env("RESULTS_DIR", str(ROOT / "results")))


settings = Settings()
