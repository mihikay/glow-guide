"""Build the processed tables: products, review snippets, ingredient facts.

    python -m glowguide.pipeline.build
"""
from __future__ import annotations

import json
import re
import time

import pandas as pd

from glowguide.config import settings
from glowguide.pipeline.ingredients import CosIng
from glowguide.pipeline.products import clean_products, product_card
from glowguide.pipeline.reviews import load_reviews, select_snippets, skin_type_stats


# Annexes of EU Regulation 1223/2009 on cosmetic products
ANNEX_MEANING = {"II": "Annex II = prohibited substances", "III": "Annex III = restricted substances",
                 "IV": "Annex IV = allowed colorants", "V": "Annex V = allowed preservatives",
                 "VI": "Annex VI = allowed UV filters"}


def paired_limits(types: str, conc: str) -> str:
    """Annex rows use lettered parts, e.g. types "(a) Rinse-off (b) Other products" and conc "(a) 3.0% (b) 2.0%".
    Pair them up so each limit sits next to the products it applies to."""
    rx = re.compile(r"\(([a-z])\)\s*")
    t_parts = {m.group(1): seg.strip(" ;,") for m, seg in _segments(rx, types)}
    c_parts = {m.group(1): seg.strip(" ;,") for m, seg in _segments(rx, conc)}
    if t_parts and c_parts and set(c_parts) <= set(t_parts):
        return "; ".join(f"{t_parts[k]}: max {c_parts[k]}" for k in sorted(c_parts))
    if types and conc:
        return f"{types}: max {conc}"
    return f"max {conc}" if conc else (types or "see conditions")


def _segments(rx, text: str):
    ms = list(rx.finditer(text or ""))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        yield m, text[m.end():end]


def ingredient_text(f: dict, n_products: int) -> str:
    parts = [f"{f['inci'].title()} (EU CosIng ingredient #{f['ref']}).",
             f"Official function: {f['function'] or 'not listed'}."]
    if f["description"] and f["description"].upper() != f["inci"]:
        parts.append(f"Description: {f['description'][:400]}.")
    for rule in f["eu_rules"]:
        txt = f"EU Annex {rule['annex']} entry {rule['ref']} limits: " + paired_limits(rule["product_types"], rule["max_concentration"])
        lead = re.compile(r"^(\([a-z]\)\s*)+")
        if rule["other"]:
            txt += f". Conditions: {lead.sub('', rule['other'])[:300]}"
        if rule["warnings"]:
            txt += f". Required warning: {lead.sub('', rule['warnings'])[:200]}"
        parts.append(txt.rstrip(". ") + ".")
    detailed = {r["ref"] for r in f["eu_rules"]}
    other = [x for x in f["restrictions"] if x not in detailed]
    if other:
        kinds = sorted({ANNEX_MEANING.get(x.split("/")[0], "") for x in other} - {""})
        parts.append(f"CosIng also lists EU regulation entries {', '.join(other)}"
                     + (f" ({'; '.join(kinds)})" if kinds else "") + "; their conditions are not included in this dataset.")
    if not f["restrictions"]:
        parts.append("CosIng lists no EU restriction entry for it.")
    parts.append(f"Appears on the label of {n_products} Sephora skincare products in this catalog.")
    return " ".join(parts)


def main() -> None:
    t0 = time.time()
    out = settings.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    cosing = CosIng.load(settings.raw_dir)
    products = clean_products(pd.read_csv(settings.raw_dir / "product_info.csv"), cosing)
    print(f"products: {len(products):,} skincare")

    reviews = load_reviews(settings.raw_dir)
    print(f"reviews: {reviews.attrs['n_raw']:,} raw -> {reviews.attrs['n_clean']:,} after dropping empty/duplicate")
    reviews = reviews[reviews["product_id"].isin(products["product_id"])]
    stats = skin_type_stats(reviews)
    products["skin_stats"] = products["product_id"].map(lambda pid: stats.get(pid, {}))
    products["review_count_clean"] = products["product_id"].map(reviews["product_id"].value_counts()).fillna(0).astype(int)
    products["text"] = products.apply(lambda p: product_card(p, p["skin_stats"]), axis=1)

    snippets = select_snippets(reviews, settings.reviews_per_product)
    name = products.set_index("product_id")[["name", "brand"]]
    snippets = snippets.join(name, on="product_id")
    snippets["text"] = snippets.apply(
        lambda r: (f"Review of {r['name']} by {r['brand']}, {int(r['rating'])}/5 stars"
                   + (f", reviewer skin type: {r['skin_type']}" if isinstance(r['skin_type'], str) else "") + ". "
                   + (f"{r['review_title']}. " if isinstance(r['review_title'], str) else "")
                   + r["review_text"].strip()), axis=1)
    snippets = snippets.drop(columns=["author_id"])  # never index or show reviewer IDs
    print(f"review snippets: {len(snippets):,} from {snippets['product_id'].nunique():,} products")

    used: dict[str, int] = {}
    for toks in products["inci_matched"]:
        for t in set(toks):
            used[t] = used.get(t, 0) + 1
    facts = [cosing.fact(i) | {"n_products": n} for i, n in used.items()]
    ing = pd.DataFrame(facts)
    ing["ingredient_id"] = "I" + ing["ref"]
    ing["text"] = [ingredient_text(f, f["n_products"]) for f in facts]
    print(f"ingredient facts: {len(ing):,} CosIng entries used by the catalog")

    for col in ["skin_stats"]:
        products[col] = products[col].map(json.dumps)
    ing["eu_rules"] = ing["eu_rules"].map(json.dumps)
    products.to_parquet(out / "products.parquet", index=False)
    snippets.to_parquet(out / "reviews.parquet", index=False)
    ing.to_parquet(out / "ingredients.parquet", index=False)
    summary = {"products": len(products), "reviews_raw": reviews.attrs["n_raw"], "reviews_clean": int(len(reviews)),
               "review_snippets": len(snippets), "ingredients": len(ing), "seconds": round(time.time() - t0, 1)}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
