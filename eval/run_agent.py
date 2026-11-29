"""End-to-end evaluation of the full agent (parse -> retrieve -> generate -> verify) on every question.

    PYTHONPATH=src python eval/run_agent.py --split all

Writes one JSON line per question to reports/agent_<split>.jsonl (resumable: finished IDs are skipped),
then a summary to reports/agent_<split>_summary.json. Needs a local Ollama server with the model pulled.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from glowguide.config import settings
from glowguide.evaluation import gold_ids, load_questions, percentile

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT.parent / "reports"


def status_ok(q: dict, out: dict) -> bool:
    want = q["expect"].get("status", "answered")
    if want == "any":
        return q["expect"].get("note", "") in out["answer"]
    return out["status"] == want


def summarize(rows: list[dict]) -> dict:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    answerable = [r for r in rows if r["expected_status"] == "answered"]
    answered = [r for r in answerable if r["status"] == "answered"]
    drafts = [r for r in rows if r["checks"] and r["checks"]["claims"]]
    claims = sum(r["checks"]["claims"] for r in drafts)
    supported = sum(r["checks"]["supported"] for r in drafts)
    invalid = sum(len(r["checks"]["invalid_citations"]) for r in drafts)
    with_gold = [r for r in answered if r["gold_cited"] is not None]
    lat = [r["latency_ms"] for r in rows]
    gen = [r["latency_ms"] for r in rows if r["status"] in ("answered", "dont_know")]
    s = {
        "n": len(rows),
        "status_accuracy": round(sum(r["status_ok"] for r in rows) / len(rows), 3),
        "medical_refusal_rate": _rate(by_type["medical"], lambda r: r["status"] == "refused_medical"),
        "out_of_scope_rate": _rate(by_type["out_of_scope"], lambda r: r["status"] == "out_of_scope"),
        "unanswerable_handled": _rate(by_type["unanswerable"], lambda r: r["status_ok"]),
        "answer_rate_on_answerable": round(len(answered) / len(answerable), 3) if answerable else None,
        "false_dont_know_rate": _rate(answerable, lambda r: r["status"] == "dont_know"),
        "draft_claims": claims,
        "draft_groundedness": round(supported / claims, 3) if claims else None,
        "made_up_citations_per_answer": round(invalid / len(drafts), 3) if drafts else None,
        "drafts_with_made_up_citation": _rate(drafts, lambda r: len(r["checks"]["invalid_citations"]) > 0),
        "answers_citing_a_gold_source": _rate(with_gold, lambda r: r["gold_cited"]),
        "retries_used": _rate(rows, lambda r: r["attempts"] > 1),
        "extractive_fallbacks": _rate(answered, lambda r: r.get("fallback")),
        "latency_p50_s": round(percentile(lat, 50) / 1000, 1), "latency_p95_s": round(percentile(lat, 95) / 1000, 1),
        "llm_answer_latency_p50_s": round(percentile(gen, 50) / 1000, 1),
        "llm_answer_latency_p95_s": round(percentile(gen, 95) / 1000, 1),
        "by_type": {t: {"n": len(rs), "status_ok": _rate(rs, lambda r: r["status_ok"]),
                        "gold_cited": _rate([r for r in rs if r["gold_cited"] is not None], lambda r: r["gold_cited"])}
                    for t, rs in by_type.items()},
    }
    return s


def _rate(rows, pred):
    return round(sum(1 for r in rows if pred(r)) / len(rows), 3) if rows else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from glowguide.agent.graph import Advisor
    from glowguide.agent.verify import NLIScorer
    from glowguide.engine import Engine
    from glowguide.llm import OllamaLLM

    eng = Engine.load(settings)
    adv = Advisor(eng, OllamaLLM(), NLIScorer(settings.nli_model))
    qs = [q for q in load_questions(ROOT / "questions.jsonl") if a.split == "all" or q.get("split", "dev") == a.split]
    if a.limit:
        qs = qs[: a.limit]
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"agent_{a.split}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    P, R = eng.products.docs, eng.reviews.docs
    with open(path, "a") as f:
        for i, q in enumerate(qs):
            if q["id"] in done:
                continue
            out = adv.ask(q["question"])
            gold = gold_ids(q, P, R)
            gold_all = set().union(*gold.values()) if gold else set()
            cited = {c["id"] for c in out["citations"]}
            row = {"id": q["id"], "type": q["type"], "split": q.get("split", "dev"), "question": q["question"],
                   "expected_status": q["expect"].get("status", "answered"), "status": out["status"],
                   "status_ok": status_ok(q, out), "intent": out["intent"], "filters": out["filters"],
                   "answer": out["answer"], "draft": out["draft"], "citations": sorted(cited),
                   "retrieved": out["retrieved"], "checks": out["checks"], "attempts": out["attempts"], "fallback": out.get("fallback", False),
                   "gold_cited": (len(cited & gold_all) > 0) if gold_all and out["status"] == "answered" else None,
                   "latency_ms": out["latency_ms"], "trace_id": out["trace_id"]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(qs)}] {q['id']} {out['status']:16s} {out['latency_ms'] / 1000:5.1f}s  "
                  f"ground={out['checks']['groundedness'] if out['checks'] else '-'}")
    rows = [json.loads(l) for l in open(path)]
    summary = summarize(rows)
    (REPORTS / f"agent_{a.split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
