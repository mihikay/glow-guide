"""Clean the Sephora skincare catalog and derive the facts the advisor filters on."""
from __future__ import annotations

import ast
import re

import pandas as pd

from glowguide.pipeline.ingredients import DRYING_ALCOHOLS, FRAGRANCE_NAMES, CosIng, parse_ingredients

_FRAG = re.compile(r"\b(FRAGRANCE|PARFUM|PERFUME|AROMA)\b")
SKIN_TYPES = ["dry", "oily", "combination", "normal"]


def _list(raw) -> list[str]:
    if not isinstance(raw, str):
        return []
    try:
        v = ast.literal_eval(raw)
        return [x.strip() for x in v if isinstance(x, str)]
    except (ValueError, SyntaxError):
        return []


def _best_for(tags: list[str]) -> list[str]:
    out = set()
    for t in tags:
        if t.lower().startswith("best for"):
            for s in SKIN_TYPES:
                if s in t.lower() or (s == "combination" and "combo" in t.lower()):
                    out.add(s)
    return sorted(out)


def clean_products(raw: pd.DataFrame, cosing: CosIng) -> pd.DataFrame:
    df = raw[raw["primary_category"] == "Skincare"].copy()
    df["tags"] = df["highlights"].map(_list)
    df["concerns"] = df["tags"].map(lambda ts: [t.split(":", 1)[1].strip() for t in ts if t.startswith("Good for:")])
    df["best_for"] = df["tags"].map(_best_for)
    df["inci"] = df["ingredients"].map(parse_ingredients)
    df["inci_matched"] = df["inci"].map(lambda toks: [m for m in (cosing.match(t) for t in toks) if m])
    df["has_ingredients"] = df["inci"].map(bool)
    # Label facts. "Fragrance-free" here means no fragrance/parfum/aroma listed on the label, which is
    # a fact about the label, not a claim about how a product smells or how skin will react.
    df["fragrance_free"] = df.apply(
        lambda r: (not (set(r["inci_matched"]) & FRAGRANCE_NAMES or any(_FRAG.search(t) for t in r["inci"])))
        if r["has_ingredients"] else None, axis=1)
    df["alcohol_free"] = df.apply(
        lambda r: (not (set(r["inci_matched"]) & DRYING_ALCOHOLS)) if r["has_ingredients"] else None, axis=1)
    df["category"] = df["secondary_category"].fillna("Other")
    df["subcategory"] = df["tertiary_category"].fillna(df["category"])
    df["price_usd"] = df["price_usd"].astype(float)
    df["name"] = df["product_name"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["brand"] = df["brand_name"].str.strip()
    df["size"] = df["size"].fillna("")
    keep = ["product_id", "name", "brand", "category", "subcategory", "price_usd", "size", "rating", "reviews",
            "loves_count", "tags", "concerns", "best_for", "inci", "inci_matched", "has_ingredients",
            "fragrance_free", "alcohol_free", "sephora_exclusive", "limited_edition", "online_only", "out_of_stock"]
    return df[keep].reset_index(drop=True)


def product_card(p: pd.Series | dict, stats: dict | None = None, max_ingredients: int = 12) -> str:
    """The text that represents a product in search and in the model's context."""
    parts = [f"{p['name']} by {p['brand']}.", f"Category: {p['category']} > {p['subcategory']}."]
    p25, r25 = p.get("price_2025"), p.get("rating_2025")
    # The 2025 file stores an average when a product comes in several sizes (e.g. 24.166667); say so.
    avg = ", averaged across sizes" if abs(round(p["price_usd"] * 100) - p["price_usd"] * 100) > 1e-6 else ""
    if p.get("source") == "2025":
        parts.append(f"Price: ${p['price_usd']:.2f} (2025{avg}).")
        if pd.notna(p.get("rating")):
            parts.append(f"Sephora rating {p['rating']:.2f}/5 from {int(p['reviews'] or 0):,} reviews (2025).")
    else:
        if pd.notna(p25):
            parts.append(f"Price: ${p25:.2f} (2025{avg}); was ${p['price_2023']:.2f}" + (f" for {p['size']}" if p["size"] else "")
                         + " in 2023.")
        else:
            parts.append(f"Price: ${p['price_usd']:.2f}" + (f" ({p['size']})." if p["size"] else "."))
        if pd.notna(p.get("rating")):
            parts.append(f"Sephora rating {p['rating']:.2f}/5 from {int(p['reviews'] or 0):,} reviews (2023)"
                         + (f"; {r25:.2f}/5 in 2025." if pd.notna(r25) else "."))
    if p["tags"]:
        parts.append("Tags: " + ", ".join(p["tags"]) + ".")
    if p["fragrance_free"] is True:
        parts.append("No fragrance/parfum on the ingredient label.")
    elif p["fragrance_free"] is False:
        parts.append("Fragrance/parfum is on the ingredient label.")
    if p.get("source") == "2025":
        if p.get("description"):
            parts.append(f"Sephora description: {p['description']}")
        parts.append("Ingredient list: not available for this product.")
    if p["inci"]:
        parts.append("First ingredients: " + ", ".join(t.title() for t in p["inci"][:max_ingredients]) + ".")
    if stats:
        bits = [f"{s} skin {v['avg_rating']:.1f}/5 ({v['n']:,} reviews, {v['pct_recommended']:.0f}% recommend)"
                for s, v in stats.items() if v["n"] >= 20]
        if bits:
            parts.append("Ratings by reviewer skin type: " + "; ".join(bits) + ".")
    return " ".join(parts)


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()
