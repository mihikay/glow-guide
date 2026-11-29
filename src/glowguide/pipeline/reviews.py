"""Load the 1.09M Sephora skincare reviews, compute per-skin-type stats, and pick review snippets to index."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLS = ["author_id", "rating", "is_recommended", "total_pos_feedback_count", "total_neg_feedback_count",
        "submission_time", "review_text", "review_title", "skin_type", "skin_tone", "product_id"]


def load_reviews(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("reviews_*.csv"))
    df = pd.concat([pd.read_csv(f, usecols=COLS, dtype={"author_id": str}, low_memory=False) for f in files],
                   ignore_index=True)
    n0 = len(df)
    df = df.dropna(subset=["review_text"])
    df = df.drop_duplicates(["product_id", "author_id", "review_text"])
    df.attrs["n_raw"], df.attrs["n_clean"] = n0, len(df)
    return df


def skin_type_stats(reviews: pd.DataFrame) -> dict[str, dict]:
    """product_id -> {skin_type: {n, avg_rating, pct_recommended}} from ALL reviews (not just the indexed ones)."""
    g = (reviews.dropna(subset=["skin_type"])
         .groupby(["product_id", "skin_type"])
         .agg(n=("rating", "size"), avg_rating=("rating", "mean"), pct_recommended=("is_recommended", "mean")))
    g["pct_recommended"] = (g["pct_recommended"] * 100).fillna(0)
    out: dict[str, dict] = {}
    for (pid, st), row in g.iterrows():
        out.setdefault(pid, {})[st] = {"n": int(row.n), "avg_rating": float(row.avg_rating),
                                        "pct_recommended": float(row.pct_recommended)}
    return out


def select_snippets(reviews: pd.DataFrame, per_product: int = 25, low_share: float = 0.3) -> pd.DataFrame:
    """Pick the most useful reviews per product: mostly the most-upvoted, plus the most-upvoted critical ones
    (rating <= 2), so the advisor can report complaints as well as praise."""
    r = reviews[reviews["review_text"].str.len().between(80, 2000)].copy()
    r["helpful"] = r["total_pos_feedback_count"].fillna(0) - 0.5 * r["total_neg_feedback_count"].fillna(0)
    r = r.sort_values(["product_id", "helpful", "submission_time"], ascending=[True, False, False])
    n_low = max(1, int(per_product * low_share))
    low = r[r["rating"] <= 2].groupby("product_id").head(n_low)
    rest = r.drop(low.index)
    slots = per_product - rest["product_id"].map(low["product_id"].value_counts()).fillna(0)
    rest = rest[rest.groupby("product_id").cumcount() < slots]
    picked = pd.concat([low, rest]).sort_values(["product_id", "helpful"], ascending=[True, False])
    picked = picked.reset_index(drop=True)
    picked["rank"] = picked.groupby("product_id").cumcount() + 1
    picked["review_id"] = picked["product_id"] + "-R" + picked["rank"].astype(str)
    return picked
