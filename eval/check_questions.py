"""Sanity-check the hand-written questions: every gold set must be non-empty and every product id real.

    PYTHONPATH=src python eval/check_questions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from glowguide.config import settings
from glowguide.evaluation import gold_ids, load_questions
from glowguide.retrieval.store import load_table

ROOT = Path(__file__).resolve().parent


def main() -> int:
    qs = load_questions(ROOT / "questions.jsonl")
    p = load_table(settings.processed_dir / "products.parquet")
    r = load_table(settings.processed_dir / "reviews.parquet")
    known = set(p["product_id"])
    bad = 0
    for q in qs:
        g = gold_ids(q, p, r)
        sizes = {k: len(v) for k, v in g.items()}
        problems = [k for k, n in sizes.items() if n == 0]
        for alts in q["gold"].get("products", []):
            problems += [a for a in alts if a not in known]
        if problems:
            bad += 1
            print(f"PROBLEM {q['id']}: {problems}  {q['question']}")
        else:
            print(f"ok {q['id']:8s} {sizes}")
    print(f"\n{len(qs)} questions, {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
