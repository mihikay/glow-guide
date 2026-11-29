"""Embed every document once and save the matrices.

    python -m glowguide.retrieval.index
"""
from __future__ import annotations

import time

import numpy as np

from glowguide.config import settings
from glowguide.retrieval.store import Embedder, load_table

COLLECTIONS = {"products": "products.parquet", "reviews": "reviews.parquet", "ingredients": "ingredients.parquet"}


def main() -> None:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    emb = Embedder(settings.embed_model)
    for name, fname in COLLECTIONS.items():
        t = time.time()
        docs = load_table(settings.processed_dir / fname)
        m = emb.encode(docs["text"].tolist(), show_progress=True)
        np.save(settings.index_dir / f"{name}.npy", m)
        print(f"{name}: {m.shape} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
