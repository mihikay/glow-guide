"""How well does query understanding extract intent and filters? No models needed.

    PYTHONPATH=src python eval/parser_eval.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from glowguide.config import settings
from glowguide.evaluation import load_questions
from glowguide.query import Catalog, parse
from glowguide.retrieval.store import load_table

ROOT = Path(__file__).resolve().parent
FIELDS = ["category", "subcategory", "max_price", "min_price", "fragrance_free", "alcohol_free", "tags",
          "include_families", "exclude_families", "skin_type", "brand"]


def evaluate(qs: list[dict], cat: Catalog) -> dict:
    intent_ok, filt_exact, field_ok, field_total, prod_ok, prod_total = 0, 0, Counter(), Counter(), 0, 0
    misses = []
    n_intent = 0
    for q in qs:
        plan = parse(q["question"], cat)
        want_intent = q["expect"].get("intent")
        if want_intent:
            n_intent += 1
            if plan.intent == want_intent:
                intent_ok += 1
            else:
                misses.append({"id": q["id"], "field": "intent", "want": want_intent, "got": plan.intent})
        if q["type"] == "recommend":
            want = q["expect"]["filters"]
            exact = True
            for f in FIELDS:
                w = want.get(f, [] if f in ("tags", "include_families", "exclude_families") else
                             (False if f in ("fragrance_free", "alcohol_free") else None))
                g = getattr(plan, f)
                if isinstance(w, list):
                    ok = sorted(w) == sorted(g)
                elif isinstance(w, (int, float)) and not isinstance(w, bool) and g is not None:
                    ok = float(w) == float(g)
                else:
                    ok = w == g
                if f in want or g not in (None, False, []):
                    field_total[f] += 1
                    field_ok[f] += ok
                if not ok:
                    exact = False
                    misses.append({"id": q["id"], "field": f, "want": w, "got": g})
            filt_exact += exact
        if q["type"] in ("product", "reviews", "compare"):
            prod_total += 1
            groups = q["gold"]["products"]
            if len(plan.products) >= len(groups) and all(any(a in plan.products for a in alts) for alts in groups):
                prod_ok += 1
            else:
                misses.append({"id": q["id"], "field": "products", "want": groups, "got": plan.products})
    n_rec = sum(q["type"] == "recommend" for q in qs)
    res = {
        "intent_accuracy": round(intent_ok / n_intent, 3), "n_intent": n_intent,
        "recommend_all_filters_exact": round(filt_exact / n_rec, 3), "n_recommend": n_rec,
        "per_field_accuracy": {f: round(field_ok[f] / field_total[f], 3) for f in FIELDS if field_total[f]},
        "product_resolution_accuracy": round(prod_ok / prod_total, 3), "n_product_questions": prod_total,
        "misses": misses,
    }
    return res


def main() -> dict:
    qs = load_questions(ROOT / "questions.jsonl")
    p = load_table(settings.processed_dir / "products.parquet")
    i = load_table(settings.processed_dir / "ingredients.parquet")
    cat = Catalog(p, i["inci"].tolist())
    res = {split: evaluate([q for q in qs if q.get("split", "dev") == split], cat) for split in ("dev", "test")}
    out = settings.data_dir.parent / "reports" / "parser_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for split, r in res.items():
        print(split, json.dumps({k: v for k, v in r.items() if k != "misses"}))
        for m in r["misses"]:
            print("  ", m)
    return res


if __name__ == "__main__":
    main()
