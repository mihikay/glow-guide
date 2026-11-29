"""Tiny in-memory catalog and fake models so the tests run in seconds with no downloads."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glowguide.config import Settings  # noqa: E402
from glowguide.engine import Engine  # noqa: E402


def _card(p):
    return (f"{p['name']} by {p['brand']}. Category: {p['category']} > {p['subcategory']}. Price: ${p['price_usd']:.2f}. "
            f"Tags: {', '.join(p['tags'])}. First ingredients: {', '.join(t.title() for t in p['inci'][:6])}.")


@pytest.fixture
def products():
    rows = [
        dict(product_id="P1", name="Barrier Repair Cream", brand="Calm Lab", category="Moisturizers", subcategory="Moisturizers",
             price_usd=24.0, tags=["Good for: Dryness", "Vegan"], inci=["AQUA", "GLYCERIN", "CERAMIDE NP", "SQUALANE"],
             fragrance_free=True, alcohol_free=True, reviews=900),
        dict(product_id="P2", name="Rose Glow Cream", brand="Petal Co", category="Moisturizers", subcategory="Moisturizers",
             price_usd=68.0, tags=["Good for: Dullness/Uneven Texture"], inci=["AQUA", "GLYCERIN", "PARFUM", "ALCOHOL DENAT."],
             fragrance_free=False, alcohol_free=False, reviews=300),
        dict(product_id="P3", name="Clear Skin BHA Wash", brand="Calm Lab", category="Cleansers", subcategory="Face Wash & Cleansers",
             price_usd=18.0, tags=["Good for: Acne/Blemishes"], inci=["AQUA", "SALICYLIC ACID", "COCO-GLUCOSIDE"],
             fragrance_free=True, alcohol_free=True, reviews=1500),
        dict(product_id="P4", name="Daily Shield Sunscreen SPF 50", brand="Sun Day", category="Sunscreen", subcategory="Face Sunscreen",
             price_usd=32.0, tags=["SPF", "Vegan"], inci=["AQUA", "ZINC OXIDE", "GLYCERIN"],
             fragrance_free=True, alcohol_free=True, reviews=700),
        dict(product_id="P5", name="Night Retinol Serum", brand="Petal Co", category="Treatments", subcategory="Face Serums",
             price_usd=45.0, tags=["Good for: Anti-Aging", "Retinol"], inci=["AQUA", "RETINOL", "SQUALANE"],
             fragrance_free=True, alcohol_free=True, reviews=400),
    ]
    df = pd.DataFrame(rows)
    df["inci_matched"] = df["inci"]
    df["rating"] = 4.3
    df["size"] = ""
    df["concerns"] = [[]] * len(df)
    df["best_for"] = [[]] * len(df)
    df["text"] = df.apply(_card, axis=1)
    return df


@pytest.fixture
def reviews():
    rows = [
        ("P1", 1, 5, "dry", "This cream saved my dry flaky skin, no scent at all and very soothing."),
        ("P1", 2, 2, "oily", "Too heavy and greasy for my oily skin, it broke me out."),
        ("P2", 1, 4, "normal", "Smells strongly of roses, glowy finish."),
        ("P3", 1, 5, "oily", "Cleared my breakouts in two weeks, a little drying."),
        ("P4", 1, 5, "combination", "No white cast at all and it does not pill under makeup."),
        ("P5", 1, 3, "dry", "Some peeling the first week but my fine lines look softer."),
    ]
    df = pd.DataFrame(rows, columns=["product_id", "rank", "rating", "skin_type", "review_text"])
    df["review_id"] = df["product_id"] + "-R" + df["rank"].astype(str)
    names = {"P1": "Barrier Repair Cream", "P2": "Rose Glow Cream", "P3": "Clear Skin BHA Wash",
             "P4": "Daily Shield Sunscreen SPF 50", "P5": "Night Retinol Serum"}
    df["name"] = df["product_id"].map(names)
    df["brand"] = "x"
    df["text"] = df.apply(lambda r: f"Review of {r['name']}, {r['rating']}/5 stars, reviewer skin type: {r['skin_type']}. "
                                    f"{r['review_text']}", axis=1)
    return df


@pytest.fixture
def ingredients():
    rows = [("I36522", "PHENOXYETHANOL", "Antimicrobial, Preservative", 2),
            ("I37595", "SALICYLIC ACID", "Keratolytic, Skin Conditioning", 1),
            ("I37479", "RETINOL", "Skin Conditioning", 1),
            ("I38968", "ZINC OXIDE", "Uv Filter", 1)]
    df = pd.DataFrame(rows, columns=["ingredient_id", "inci", "function", "n_products"])
    df["text"] = df.apply(lambda r: f"{r['inci'].title()} (EU CosIng ingredient #{r['ingredient_id'][1:]}). "
                                    f"Official function: {r['function']}.", axis=1)
    return df


class FakeEmbedder:
    """Bag-of-words hashing 'embedding': deterministic and good enough to exercise the dense path."""
    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,!?").encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, **_):
        return np.stack([self._vec(t) for t in texts])

    def query(self, text):
        return self._vec(text.replace("Represent this sentence for searching relevant passages: ", ""))


class FakeReranker:
    def score(self, query, texts):
        q = set(query.lower().split())
        return [len(q & set(t.lower().split())) for t in texts]


class FakeNLI:
    """'Entailed' when most content words of the claim appear in the source."""

    def entailment(self, pairs):
        out = []
        for premise, hyp in pairs:
            words = [w.strip(".,!?$").lower() for w in hyp.split() if len(w) > 3]
            p = premise.lower()
            out.append(sum(w in p for w in words) / max(1, len(words)))
        return out


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.last_usage = {}

    def chat(self, messages, **_):
        self.calls.append(messages)
        return self.replies.pop(0) if self.replies else "I don't know based on my sources."


@pytest.fixture
def engine(products, reviews, ingredients, tmp_path):
    emb = FakeEmbedder()
    embeddings = {"products": emb.encode(products["text"].tolist()), "reviews": emb.encode(reviews["text"].tolist()),
                  "ingredients": emb.encode(ingredients["text"].tolist())}
    cfg = Settings(data_dir=tmp_path, trace_dir=tmp_path / "traces")
    return Engine(products, reviews, ingredients, embeddings, emb, FakeReranker(), cfg)
