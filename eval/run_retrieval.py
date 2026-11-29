"""Retrieval evaluation with ablations: which parts of the search stack actually help?

    PYTHONPATH=src python eval/run_retrieval.py [--split dev|test|all]

For each question type it runs the same questions through several retrieval configurations and
scores the ranked IDs against the gold sets in questions.jsonl. No LLM is involved, so this is fast.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from glowguide.config import settings
from glowguide.engine import Engine, SearchConfig
from glowguide.evaluation import (all_found, gold_ids, hit_at, load_questions, mrr, ndcg_at, percentile,
                                  precision_at)
from glowguide.query import Plan, parse

ROOT = Path(__file__).resolve().parent
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1000


def summarize(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("id", "ms")]
    out = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys}
    ms = [r["ms"] for r in rows]
    out.update(n=len(rows), p50_ms=round(percentile(ms, 50), 1), p95_ms=round(percentile(ms, 95), 1))
    return out


def run(split: str) -> dict:
    eng = Engine.load(settings)
    qs = [q for q in load_questions(ROOT / "questions.jsonl") if split == "all" or q.get("split", "dev") == split]
    P, R = eng.products.docs, eng.reviews.docs
    results: dict = {"split": split}

    # 1) Recommendations: product search with filters; gold = products satisfying the question's rule
    rec = [q for q in qs if q["type"] == "recommend"]
    configs = {f"{m}": SearchConfig(mode=m) for m in MODES}
    configs["hybrid_rerank, no filters"] = SearchConfig(mode="hybrid_rerank", use_filters=False)
    configs["hybrid_rerank, no concern expansion"] = SearchConfig(mode="hybrid_rerank", expand_concerns=False)
    results["recommend"] = {}
    for name, sc in configs.items():
        rows = []
        for q in rec:
            gold = gold_ids(q, P, R)["products"]
            plan = parse(q["question"], eng.catalog)
            hits, ms = timed(lambda: eng.search_products(plan, k=10, sc=sc))
            ranked = [h.id for h in hits]
            rows.append({"id": q["id"], "precision@5": precision_at(ranked, gold, 5), "hit@1": hit_at(ranked, gold, 1),
                         "hit@5": hit_at(ranked, gold, 5), "ndcg@10": ndcg_at(ranked, gold, 10), "ms": ms})
        results["recommend"][name] = summarize(rows)
        print("recommend", name, results["recommend"][name])

    # 2) Named products (product / reviews / compare questions): are all named products retrieved?
    named = [q for q in qs if q["type"] in ("product", "reviews", "compare")]
    results["named_products"] = {}
    for name in ["parser + hybrid_rerank fallback"] + [f"search only: {m}" for m in MODES]:
        rows = []
        for q in named:
            groups = q["gold"]["products"]
            plan = parse(q["question"], eng.catalog)

            def go():
                if name.startswith("parser"):
                    ids = list(plan.products)
                    bare = Plan(question=q["question"])
                    ids += [h.id for h in eng.search_products(bare, k=5, sc=SearchConfig(use_filters=False))
                            if h.id not in ids]
                    return ids
                bare = Plan(question=q["question"])
                return [h.id for h in eng.search_products(bare, k=5, sc=SearchConfig(mode=name.split(": ")[1],
                                                                                      use_filters=False))]
            ranked, ms = timed(go)
            rows.append({"id": q["id"], "all_found@5": all_found(ranked, groups, 5),
                         "all_found@3": all_found(ranked, groups, 3), "ms": ms})
        results["named_products"][name] = summarize(rows)
        print("named", name, results["named_products"][name])

    # 3) Review mining: does the pipeline surface reviews of the right product that talk about the asked aspect?
    revq = [q for q in qs if q["type"] == "reviews"]
    results["reviews"] = {}
    for name in MODES + ["hybrid_rerank, no product restriction"]:
        rows = []
        for q in revq:
            gold = gold_ids(q, P, R)["reviews"]
            plan = parse(q["question"], eng.catalog)
            mode = name.split(",")[0]
            pids = None if "no product" in name else (plan.products or None)
            hits, ms = timed(lambda: eng.mine_reviews(q["question"], pids, plan.skin_type, k=6, sc=SearchConfig(mode=mode)))
            ranked = [h.id for h in hits]
            rows.append({"id": q["id"], "hit@1": hit_at(ranked, gold, 1), "hit@3": hit_at(ranked, gold, 3),
                         "precision@6": precision_at(ranked, gold, 6), "mrr": mrr(ranked, gold, 6), "ms": ms})
        results["reviews"][name] = summarize(rows)
        print("reviews", name, results["reviews"][name])

    # 4) Ingredient facts
    ingq = [q for q in qs if q["type"] == "ingredient"]
    results["ingredients"] = {}
    for name in ["agent lookup (name match + search)"] + MODES:
        rows = []
        for q in ingq:
            gold = set(q["gold"]["ingredients"])
            plan = parse(q["question"], eng.catalog)
            if name.startswith("agent"):
                hits, ms = timed(lambda: eng.lookup_ingredient(plan, k=3))
                ranked = [h.id for h in hits]
            else:
                hits, ms = timed(lambda: eng.ingredients.search(q["question"], name, None, k=5, reranker=eng.reranker))
                ranked = [h.id for h in hits]
            rows.append({"id": q["id"], "hit@1": hit_at(ranked, gold, 1), "hit@3": hit_at(ranked, gold, 3),
                         "mrr": mrr(ranked, gold, 5), "ms": ms})
        results["ingredients"][name] = summarize(rows)
        print("ingredients", name, results["ingredients"][name])
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    a = ap.parse_args()
    res = run(a.split)
    out = settings.data_dir.parent / "reports" / f"retrieval_{a.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print("saved", out)
