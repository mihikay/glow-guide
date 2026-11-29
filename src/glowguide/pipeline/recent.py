"""Newer Sephora reviews (mostly 2024-2025) layered on top of the 2023 catalog.

Source: "Sephora Skincare Reviews & Sentiment" by Natasha Messier (Kaggle, MIT license), scraped from sephora.com
in 2025. It is much smaller than the 2023 dataset and has no ingredient lists or reviewer skin types, so it adds to
the main catalog instead of replacing it:
- products that are already in the catalog get their 2025 reviews, price and rating;
- skincare products that aren't get a card of their own, marked as having no ingredient list.

The raw file repeats a review once for every marketing label its product carries (vegan, clean, ...), so reviews
are de-duplicated by review ID and the labels are collected per product.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RECENT_FILE = "sephora_2025_reviews.csv"

# Sephora URL slug -> (category, subcategory) used by the 2023 catalog. Body, hair, makeup and fragrance are dropped.
SLUGS = {
    "face-serum": ("Treatments", "Face Serums"),
    "face-creams": ("Moisturizers", "Moisturizers"),
    "night-cream": ("Moisturizers", "Night Creams"),
    "face-mist-face-spray": ("Moisturizers", "Mists & Essences"),
    "tinted-moisturizer": ("Moisturizers", "BB & CC Creams"),
    "face-wash-facial-cleanser": ("Cleansers", "Face Wash & Cleansers"),
    "cleanser": ("Cleansers", "Face Wash & Cleansers"),
    "facial-toner-skin-toner": ("Cleansers", "Toners"),
    "exfoliating-scrub-exfoliator": ("Cleansers", "Exfoliators"),
    "makeup-remover-skincare": ("Cleansers", "Makeup Removers"),
    "face-wipes": ("Cleansers", "Face Wipes"),
    "blotting-paper-oil-control-skincare": ("Cleansers", "Blotting Papers"),
    "eye-cream-dark-circles": ("Eye Care", "Eye Creams & Treatments"),
    "eye-mask": ("Eye Care", "Eye Masks"),
    "face-sunscreen": ("Sunscreen", "Face Sunscreen"),
    "facial-treatment-masks": ("Masks", "Face Masks"),
    "sheet-masks": ("Masks", "Sheet Masks"),
    "acne-products-acne-cream": ("Treatments", "Blemish & Acne Treatments"),
    "facial-peels": ("Treatments", "Facial Peels"),
    "lip-balm-lip-care": ("Lip Balms & Treatments", "Lip Balms & Treatments"),
    "skin-care-sets-travel-value": ("Value & Gift Sets", "Value & Gift Sets"),
    "skin-care-gift-sets": ("Value & Gift Sets", "Value & Gift Sets"),
    "mini-skincare": ("Mini Size", "Mini Size"),
    "shop-travel-size-skincare": ("Mini Size", "Mini Size"),
    "face-tanner-self-tanner-face": ("Self Tanners", "For Face"),
    "anti-aging-tools": ("High Tech Tools", "Anti-Aging"),
    "facial-cleansing-brushes": ("High Tech Tools", "Facial Cleansing Brushes"),
}
LABEL_TAGS = {"vegan": "Vegan", "cruelty-free": "Cruelty-Free", "clean": "Clean at Sephora",
              "planet": "Planet Aware"}
NEW_ID_BASE = 900000


def norm(s: str) -> str:
    s = str(s).lower().replace("&", " and ").replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+% ]", " ", s)).strip()


def load_recent(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / RECENT_FILE)
    n0 = len(df)
    labels = df.groupby(["name", "brand"])["label"].agg(lambda s: sorted(set(s))).rename("labels")
    cats = df.groupby(["name", "brand"])["category"].agg(lambda s: s.value_counts().index[0]).rename("slug")
    df = df.drop_duplicates("review_id").dropna(subset=["text"])
    df = df.drop_duplicates(["name", "brand", "text"])
    df = df.join(labels, on=["name", "brand"]).join(cats, on=["name", "brand"])
    df["date"] = pd.to_datetime(df["date_published"], errors="coerce")
    df.attrs["n_raw"], df.attrs["n_clean"] = n0, len(df)
    return df


# Words the 2025 site adds or drops on the same product ("Refillable", "Face", "PA+++"). Two names may differ only
# in these; anything else ("Eye", "Super", "Collagen", "Milkfoliant" vs "Microfoliant") means a different product.
HARMLESS = {"refillable", "face", "sunscreen", "natural", "pore", "treatment", "serum", "moisturizer", "cream", "mask",
            "hyaluronic", "pa++", "pa+++", "pa++++", "lotion", "with", "and", "the"}
TYPES = {"serum", "cream", "mask", "treatment", "moisturizer", "lotion"}   # "Serum" vs "Cream" is never a rename


def _same_product(a: set, b: set) -> bool:
    only_a, only_b = a - b, b - a
    return ((only_a | only_b) <= HARMLESS and bool((a & b) - HARMLESS)
            and not (only_a & TYPES and only_b & TYPES))


def match_products(recent: pd.DataFrame, catalog: pd.DataFrame) -> dict[tuple, str]:
    """(name, brand) in the 2025 file -> product_id in the 2023 catalog.
    Exact match on normalized brand + name first. Otherwise, within the same brand, the names may differ only in
    HARMLESS words (checked by hand on every such match; see eval/recent_matches.csv)."""
    cat = catalog.assign(nb=catalog["brand"].map(norm), nn=catalog["name"].map(norm))
    by_brand = {b: g for b, g in cat.groupby("nb")}
    out = {}
    for name, brand in recent[["name", "brand"]].drop_duplicates().itertuples(index=False):
        g = by_brand.get(norm(brand))
        if g is None:
            continue
        n = norm(name)
        exact = g[g["nn"] == n]
        if len(exact):
            out[(name, brand)] = exact.sort_values("reviews", ascending=False)["product_id"].iloc[0]
            continue
        toks = set(n.split())
        close = [(pid, rv) for pid, cn, rv in zip(g["product_id"], g["nn"], g["reviews"])
                 if _same_product(toks, set(cn.split()))]
        if close:
            out[(name, brand)] = max(close, key=lambda x: x[1])[0]
    return out


def new_products(recent: pd.DataFrame, matched: dict[tuple, str]) -> pd.DataFrame:
    """Cards for skincare products that only appear in the 2025 data."""
    rows = []
    prods = (recent[~recent.set_index(["name", "brand"]).index.isin(list(matched))]
             .groupby(["name", "brand"], as_index=False)
             .agg(slug=("slug", "first"), price=("price", lambda s: s.mode().iloc[0]), rating=("aggregate_rating", "first"),
                  n=("review_count", "max"), labels=("labels", "first"), description=("description", "first")))
    prods = prods[prods["slug"].isin(SLUGS)].sort_values(["brand", "name"]).reset_index(drop=True)
    for i, p in prods.iterrows():
        cat, sub = SLUGS[p["slug"]]
        rows.append({"product_id": f"P{NEW_ID_BASE + i}", "name": p["name"], "brand": p["brand"], "category": cat,
                     "subcategory": sub, "price_usd": float(p["price"]), "size": "",
                     "rating": float(p["rating"]) if pd.notna(p["rating"]) else None,
                     "reviews": int(p["n"]) if pd.notna(p["n"]) else 0, "loves_count": 0,
                     "tags": [LABEL_TAGS[x] for x in p["labels"] if x in LABEL_TAGS], "concerns": [], "best_for": [],
                     "inci": [], "inci_matched": [], "has_ingredients": False, "fragrance_free": None,
                     "alcohol_free": None, "sephora_exclusive": False, "limited_edition": False, "online_only": False,
                     "out_of_stock": False, "description": str(p["description"] or "")[:300], "source": "2025"})
    return pd.DataFrame(rows)


def recent_snippets(recent: pd.DataFrame, ids: dict[tuple, str], start_rank: dict[str, int]) -> pd.DataFrame:
    """Every 2025 review (30 to 2,000 characters) of a catalog product, as extra review snippets."""
    r = recent[recent["text"].str.len().between(30, 2000)].copy()
    r["product_id"] = [ids.get(k) for k in zip(r["name"], r["brand"])]
    r = r.dropna(subset=["product_id"]).sort_values(["product_id", "date"], ascending=[True, False])
    r["rank"] = r.groupby("product_id").cumcount() + 1 + r["product_id"].map(start_rank).fillna(0).astype(int)
    return pd.DataFrame({"product_id": r["product_id"], "rank": r["rank"],
                         "review_id": r["product_id"] + "-R" + r["rank"].astype(str),
                         "rating": r["rating_value"], "review_title": r["title"], "review_text": r["text"],
                         "skin_type": None, "submission_time": r["date"].dt.strftime("%Y-%m-%d"),
                         "helpful": 0.0, "source": "2025"}).reset_index(drop=True)
