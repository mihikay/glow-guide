"""Gold-set logic and metrics for the evaluation harness (used by eval/*.py and the tests)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def product_rule_mask(products: pd.DataFrame, rule: dict) -> np.ndarray:
    """Which products satisfy a recommend question's gold rule (hard constraints + concern relevance)."""
    d = products
    m = np.ones(len(d), dtype=bool)
    if "category" in rule:
        m &= (d["category"] == rule["category"]).to_numpy()
    if "subcategory" in rule:
        m &= (d["subcategory"] == rule["subcategory"]).to_numpy()
    if "max_price" in rule:
        m &= (d["price_usd"] <= rule["max_price"]).to_numpy()
    if "min_price" in rule:
        m &= (d["price_usd"] >= rule["min_price"]).to_numpy()
    if rule.get("fragrance_free"):
        m &= (d["fragrance_free"] == True).to_numpy()  # noqa: E712
    if rule.get("alcohol_free"):
        m &= (d["alcohol_free"] == True).to_numpy()  # noqa: E712
    if "brand" in rule:
        m &= (d["brand"] == rule["brand"]).to_numpy()
    for t in rule.get("tags_all", []):
        m &= d["tags"].map(lambda ts, t=t: t in ts).to_numpy()
    if rule.get("inci_any"):
        rx = re.compile("|".join(rule["inci_any"]))
        m &= d["inci_matched"].map(lambda xs: any(rx.search(x) for x in xs)).to_numpy()
    if rule.get("inci_none"):
        rx = re.compile("|".join(rule["inci_none"]))
        m &= d["inci_matched"].map(lambda xs: bool(xs) and not any(rx.search(x) for x in xs)).to_numpy()
    if "concern" in rule:
        c = rule["concern"]
        rx = re.compile("|".join(c.get("inci_any", ["$^"])))
        tag = d["tags"].map(lambda ts: any(t in ts for t in c.get("tags_any", []))).to_numpy()
        ing = d["inci_matched"].map(lambda xs: any(rx.search(x) for x in xs)).to_numpy()
        m &= tag | ing
    return m


def review_gold(reviews: pd.DataFrame, g: dict) -> set[str]:
    r = reviews[reviews["product_id"].isin(g["product_ids"])]
    if "pattern" in g:
        r = r[r["review_text"].str.contains(g["pattern"], case=False, regex=True)]
    if "max_rating" in g:
        r = r[r["rating"] <= g["max_rating"]]
    if "skin_type" in g:
        r = r[r["skin_type"] == g["skin_type"]]
    if "min_year" in g:
        r = r[pd.to_datetime(r["submission_time"], errors="coerce").dt.year >= g["min_year"]]
    return set(r["review_id"])


def gold_ids(q: dict, products: pd.DataFrame, reviews: pd.DataFrame) -> dict[str, set[str]]:
    """Per question: which document IDs count as relevant, by collection."""
    g = q["gold"]
    out: dict[str, set[str]] = {}
    if "products_rule" in g:
        out["products"] = set(products.loc[product_rule_mask(products, g["products_rule"]), "product_id"])
    if "products" in g:
        out["products"] = {pid for alts in g["products"] for pid in alts}
    if "reviews" in g:
        out["reviews"] = review_gold(reviews, g["reviews"])
    if "ingredients" in g:
        out["ingredients"] = set(g["ingredients"])
    return out


# ---------- ranking metrics ----------
def hit_at(ranked: list[str], gold: set[str], k: int) -> float:
    return float(any(x in gold for x in ranked[:k]))


def precision_at(ranked: list[str], gold: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(x in gold for x in top) / k if top else 0.0


def mrr(ranked: list[str], gold: set[str], k: int = 10) -> float:
    for i, x in enumerate(ranked[:k]):
        if x in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: list[str], gold: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def all_found(ranked: list[str], alt_groups: list[list[str]], k: int) -> float:
    """For product/compare questions: every named product (any of its listings) is in the top k."""
    top = set(ranked[:k])
    return float(all(any(a in top for a in alts) for alts in alt_groups))


def percentile(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p)) if xs else 0.0
