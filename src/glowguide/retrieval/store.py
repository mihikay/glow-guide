"""The three searchable collections and their hybrid search.

Each collection (products, reviews, ingredients) keeps:
- a table of documents with metadata used for filtering,
- a BM25 keyword index,
- a matrix of normalized embeddings for meaning-based search.

Search is pre-filtered: a boolean mask from the metadata filters is applied to the full score
vectors before anything is ranked, so filters can never be "forgotten" by a later step.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from glowguide.retrieval.text import tokenize

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention


@dataclass
class Hit:
    id: str
    score: float
    text: str
    meta: dict = field(default_factory=dict)


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list votes 1/(k + rank) for its items. Robust to different score scales."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


def _top(scores: np.ndarray, mask: np.ndarray | None, n: int) -> list[int]:
    s = scores.copy()
    if mask is not None:
        s[~mask] = -np.inf
    n = min(n, int(np.isfinite(s).sum()))
    if n <= 0:
        return []
    idx = np.argpartition(-s, n - 1)[:n]
    return [int(i) for i in idx[np.argsort(-s[idx])]]


class Collection:
    def __init__(self, name: str, docs: pd.DataFrame, id_col: str, embeddings: np.ndarray | None,
                 embed_query: Callable[[str], np.ndarray] | None = None):
        self.name = name
        self.docs = docs.reset_index(drop=True)
        self.id_col = id_col
        self.ids = self.docs[id_col].tolist()
        self.pos = {d: i for i, d in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(t) for t in self.docs["text"]])
        self.emb = embeddings
        self.embed_query = embed_query

    def __len__(self) -> int:
        return len(self.docs)

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))

    def dense_scores(self, query: str) -> np.ndarray:
        if self.emb is None or self.embed_query is None:
            raise RuntimeError(f"{self.name}: no embeddings loaded")
        return self.emb @ self.embed_query(QUERY_PREFIX + query)

    def search(self, query: str, mode: Mode = "hybrid_rerank", mask: np.ndarray | None = None, k: int = 6,
               candidates: int = 40, rrf_k: int = 60, reranker=None, timings: dict | None = None) -> list[Hit]:
        timings = timings if timings is not None else {}
        rankings = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            rankings.append(_top(self.bm25_scores(query), mask, candidates))
            timings["bm25_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            rankings.append(_top(self.dense_scores(query), mask, candidates))
            timings["dense_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if len(rankings) == 1:
            fused = [(i, 1.0 / (rrf_k + r + 1)) for r, i in enumerate(rankings[0])]
        else:
            fused = rrf(rankings, rrf_k)[:candidates]
        if mode == "hybrid_rerank" and reranker is not None and fused:
            t = time.perf_counter()
            idx = [i for i, _ in fused]
            scores = reranker.score(query, [self.docs.at[i, "text"] for i in idx])
            fused = sorted(zip(idx, scores), key=lambda x: -x[1])
            timings["rerank_ms"] = round((time.perf_counter() - t) * 1000, 1)
        return [self.hit(i, s) for i, s in fused[:k]]

    def hit(self, i: int, score: float = 1.0) -> Hit:
        row = self.docs.iloc[i]
        meta = {c: row[c] for c in self.docs.columns if c not in ("text",)}
        return Hit(id=row[self.id_col], score=float(score), text=row["text"], meta=meta)

    def get(self, doc_id: str) -> Hit | None:
        i = self.pos.get(doc_id)
        return None if i is None else self.hit(i)


class Embedder:
    """Local sentence-embedding model (BGE small by default). Loaded lazily."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.model.max_seq_length = 256

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=show_progress, convert_to_numpy=True).astype(np.float32)

    def query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class Reranker:
    """Cross-encoder reranker: reads the query and each candidate together, which is slower but more precise."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=320)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=32)]


def load_table(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("skin_stats", "eu_rules"):
        if col in df.columns:
            df[col] = df[col].map(lambda s: json.loads(s) if isinstance(s, str) else s)
    for col in ("tags", "concerns", "best_for", "inci", "inci_matched", "restrictions"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
    return df
