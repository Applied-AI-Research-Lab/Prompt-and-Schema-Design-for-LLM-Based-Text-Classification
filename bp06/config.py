from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
TASKS_DIR = DATA_DIR / "tasks"
RECORDS_DIR = DATA_DIR / "records"
RESULTS_ROOT = PROJECT_ROOT / "results"
ROUND1 = os.environ.get("BP06_ROUND1") == "1"
ROUND1_TASKS_DIR = DATA_DIR / "tasks_round1"
ROUND1_RECORDS_DIR = DATA_DIR / "records_round1"
EXTERNAL_DIR = PROJECT_ROOT / "external"

SEED = 20261010
TASKS = ["cfpb", "clinc"] if ROUND1 else ["cfpb"]
MIRROR = "davidheineman/consumer-finance-complaints-large"
DATE_MIN, DATE_MAX = "2023-07-01", "2024-05-31"
NARRATIVE_CHARS = 8000
N_TEST = 2000
N_E1 = 1000
N_E2_PER_PRODUCT = 200
N_E4_HELDOUT = 300
HELDOUT_PRODUCTS = ["Student loan", "Vehicle loan or lease"]
TRAIN_POOL = 20000

E1 = [f"e1_{t}_{b}" for t in ("product", "issue") for b in ("b1", "b4", "b8", "b8last", "b1rep")]
E2 = ["e2_issue", "e2_sub_gold", "e2_flat", "e2_both"]
E3 = ["e3_label", "e3_def", "e3_rules", "e3_swap"]
E4 = ["e4_none", "e4_other", "e4_noinfo"]
ALL_CONDITIONS = E1 + E2 + E3 + E4
MULTI_QUESTION = {"e2_both"} | {c for c in E1}

JEV = {
    "base_url": os.environ.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai/v1/systemone"),
    "model": os.environ.get("JEV_MODEL", "jev-1.13.0"),
    "api_key_env": "TYPESAFE_API_KEY",
    "usd_per_m_input": 0.042,
    "concurrency": int(os.environ.get("JEV_CONCURRENCY", "12")),
    "timeout_s": 60.0,
    "max_retries": 8,
}
PPLX_API = {
    "base_url": os.environ.get("PPLX_BASE_URL", "https://api.perplexity.ai/v1/decisions"),
    "model": os.environ.get("PPLX_MODEL", "pplx-decider-v1.1-27b"),
    "api_key_env": "PERPLEXITY_API_KEY",
    "usd_per_m_input": 0.02,
    "concurrency": int(os.environ.get("PPLX_CONCURRENCY", "8")),
    "timeout_s": 90.0,
    "max_retries": 8,
}
OPENAI = {
    "base_url": os.environ.get("OPENAI_DECISIONS_URL", "https://api.openai.com/v1/decisions"),
    "model": os.environ.get("OPENAI_DECISION_MODEL", "gpt-6-luna"),
    "api_key_env": "OPENAI_API_KEY",
    "usd_per_m_input": 0.10,
    "concurrency": int(os.environ.get("OPENAI_CONCURRENCY", "8")),
    "timeout_s": 60.0,
    "max_retries": 8,
    "format": "openai",
}
API_PROVIDERS = {"jev": JEV, "pplx_api": PPLX_API, "openai": OPENAI}
MULTI_QUESTION_MODELS = {"jev", "pplx_api", "openai", "clef", "clef_flash", "mock"}

HF_MODELS = {
    "clef": "Cloudflare/clef",
    "clef_flash": "Cloudflare/clef-flash",
    "pplx": "perplexity-ai/pplx-decider-v1.1-27b",
    "qwen": "Qwen/Qwen3.8-27B-FP8",
    "gemma": "google/gemma-4-31B-it",
    "modernbert": "answerdotai/ModernBERT-large",
    "mac_readout": "Qwen/Qwen3-0.6B",
}

READOUT_TOP_LOGPROBS = 64
READOUT_PRUNE = 1e-5
VLLM_MAX_MODEL_LEN = int(os.environ.get("VLLM_MAX_MODEL_LEN", "8192"))
VLLM_GPU_MEM = float(os.environ.get("VLLM_GPU_MEM", "0.90"))
THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 4096, "reasoning_effort": "low"}

GPU_HOUR_USD = 2.50
TOST_MARGIN = 0.02
BOOTSTRAP_N = 10000


def results_dir(run_name: str = "main") -> Path:
    return RESULTS_ROOT / run_name


def raw_path(run_name: str, model: str, task: str, condition: str) -> Path:
    return results_dir(run_name) / "raw" / model / task / f"{condition}.jsonl"


def records_path(task: str, condition: str) -> Path:
    return (ROUND1_RECORDS_DIR if ROUND1 else RECORDS_DIR) / task / f"{condition}.jsonl"


def conditions_for(task: str, model: str) -> list[str]:
    if ROUND1:
        from .config_round1 import round1_conditions_for
        return round1_conditions_for(task, model)
    if model == "modernbert":
        return ["e3_def"]
    if model in MULTI_QUESTION_MODELS:
        return list(ALL_CONDITIONS)
    return [c for c in ALL_CONDITIONS if c not in MULTI_QUESTION]
