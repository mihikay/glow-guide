"""All paths, model names and tunable settings in one place.

Every value can be overridden with an environment variable (GLOW_<NAME>), so the same code runs
on a laptop, in Docker, or on a cloud container without edits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"GLOW_{name}", default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(_env("DATA_DIR", str(ROOT / "data")))
    trace_dir: Path = Path(_env("TRACE_DIR", str(ROOT / "traces")))

    # Local models
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    llm_model: str = _env("LLM_MODEL", "qwen2.5:3b")
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    rerank_model: str = _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli_model: str = _env("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")

    # Retrieval
    candidates: int = int(_env("CANDIDATES", "40"))   # pulled from each retriever before fusion
    rrf_k: int = int(_env("RRF_K", "60"))             # reciprocal rank fusion constant
    top_k: int = int(_env("TOP_K", "6"))              # sources handed to the model per tool

    # Review selection (keeps the local index small enough to build on a laptop)
    reviews_per_product: int = int(_env("REVIEWS_PER_PRODUCT", "25"))

    # Answer checking
    support_threshold: float = float(_env("SUPPORT_THRESHOLD", "0.5"))
    llm_timeout_s: float = float(_env("LLM_TIMEOUT_S", "180"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


settings = Settings()
