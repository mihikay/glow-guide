"""The advisor agent as a LangGraph state machine.

    understand -> guard --(medical / out of scope)--> canned reply ---------------------> finish
                       \\-> retrieve (tools chosen by intent) -> generate -> verify --ok--> finish
                                                                    ^           |
                                                                    \\--retry----/ (once, with feedback)

Why a router graph instead of letting the model pick tools freely: a 3B model running on a laptop
CPU is unreliable at free-form tool calling, and every extra model call costs ~10-30 seconds.
Routing on a parsed plan is fast, testable and predictable; the model's job is reduced to the part
it is good at: writing a grounded answer from the sources it is given.
"""
from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from glowguide.agent import guardrails
from glowguide.agent.prompts import build_messages
from glowguide.agent.verify import Verdict, verify
from glowguide.engine import Engine, SearchConfig, Source
from glowguide.query import Plan, parse
from glowguide.tracing import Trace


class State(TypedDict, total=False):
    question: str
    plan: Plan
    sources: list[Source]
    draft: str
    verdict: Verdict
    answer: str
    status: str            # answered | refused_medical | out_of_scope | dont_know | error
    attempts: int
    note: str
    fallback: bool
    fallback_ids: list[str]
    trace: Trace


class Advisor:
    def __init__(self, engine: Engine, llm, nli=None, search: SearchConfig | None = None, verify_answers: bool = True,
                 max_attempts: int = 2):
        self.engine, self.llm, self.nli = engine, llm, nli
        self.search = search or SearchConfig()
        self.verify_answers = verify_answers
        self.max_attempts = max_attempts
        self.graph = self._build()

    # ---------- nodes ----------
    def understand(self, s: State) -> State:
        with s["trace"].span("understand") as a:
            plan = parse(s["question"], self.engine.catalog)
            a.update(intent=plan.intent, filters=plan.filter_summary(), products=plan.products,
                     ingredients=plan.ingredient_terms)
        note = guardrails.NOT_IN_CATALOG.format(brand=plan.missing_brand) if plan.missing_brand else ""
        return {"plan": plan, "attempts": 0, "note": note}

    def route_after_understand(self, s: State) -> str:
        return "canned" if s["plan"].intent in ("medical", "out_of_scope") else "retrieve"

    def canned(self, s: State) -> State:
        plan = s["plan"]
        with s["trace"].span("guardrail", intent=plan.intent, reason=plan.medical_reason):
            if plan.intent == "out_of_scope":
                return {"answer": guardrails.OUT_OF_SCOPE, "status": "out_of_scope", "sources": []}
            text = guardrails.medical_reply(plan)
            sources: list[Source] = []
            if plan.ingredient_terms or plan.include_families or plan.exclude_families:
                facts = self.engine.lookup_ingredient(plan, k=1)
                if facts:
                    f = facts[0]
                    fn = re.search(r"Official function: ([^.]*)\.", f.text)
                    if fn:
                        text += f" For reference, the EU's official function listed for {f.meta.get('inci', '').title()} is \"{fn.group(1)}\" [{f.id}]."
                        sources = [f]
            return {"answer": text, "status": "refused_medical", "sources": sources}

    def retrieve(self, s: State) -> State:
        plan, eng, sc = s["plan"], self.engine, self.search
        sources: list[Source] = []
        with s["trace"].span("retrieve", intent=plan.intent) as a:
            calls = []
            if plan.intent in ("product", "reviews", "compare") and plan.products:
                pids = plan.products[:3]
                sources += eng.get_products(pids, full_ingredients=plan.intent != "reviews")
                calls.append(("get_products", pids))
                per = 6 if plan.intent == "reviews" else (2 if plan.intent == "compare" else 3)
                for pid in pids:
                    sources += eng.mine_reviews(plan.question, [pid], plan.skin_type, k=per, sc=sc, recent=plan.recent)
                calls.append(("mine_reviews", per))
            elif plan.intent == "ingredient":
                sources += eng.lookup_ingredient(plan, k=3, sc=sc)
                calls.append(("lookup_ingredient", plan.ingredient_terms or plan.include_families))
            else:  # recommend
                t: dict = {}
                prods = eng.search_products(plan, k=5, sc=sc, timings=t)
                sources += prods
                calls.append(("search_products", t))
                for p in prods[:3]:
                    sources += eng.mine_reviews(plan.question, [p.id], plan.skin_type, k=1, sc=sc, recent=plan.recent)
                calls.append(("mine_reviews", [p.id for p in prods[:3]]))
                if plan.include_families:
                    sources += eng.lookup_ingredient(plan, k=1, sc=sc)[:1]
                    calls.append(("lookup_ingredient", plan.include_families))
            a.update(tool_calls=[c[0] for c in calls], source_ids=[x.id for x in sources])
        return {"sources": sources}

    def generate(self, s: State) -> State:
        plan = s["plan"]
        if not s["sources"]:
            return {"draft": ""}
        feedback = ""
        if s.get("verdict") is not None and s["attempts"] > 0:
            bad = [c for c in s["verdict"].claims if not c.supported][:3]
            feedback = " ".join(f'"{c.text}" ({c.reason}).' for c in bad)
        msgs = build_messages(plan.question, plan.intent, s["sources"], plan.filter_summary(), feedback)
        with s["trace"].span("generate", model=getattr(self.llm, "model", "?"), attempt=s["attempts"] + 1) as a:
            draft = self.llm.chat(msgs)
            a.update(chars=len(draft), **getattr(self.llm, "last_usage", {}))
        return {"draft": draft, "attempts": s["attempts"] + 1}

    def check(self, s: State) -> State:
        src = {x.id: x.text for x in s["sources"]}
        with s["trace"].span("verify") as a:
            v = verify(s.get("draft", ""), src, self.nli if self.verify_answers else None,
                       threshold=self.engine.cfg.support_threshold)
            a.update(claims=v.n_claims, supported=v.n_supported, invalid_citations=v.invalid_citations,
                     groundedness=round(v.groundedness, 2))
        return {"verdict": v}

    def route_after_verify(self, s: State) -> str:
        v = s["verdict"]
        if v.n_claims and v.groundedness < 0.5 and s["attempts"] < self.max_attempts:
            return "retry"
        return "finish"

    def finish(self, s: State) -> State:
        v = s["verdict"]
        if v.n_supported == 0:
            products = [x for x in s.get("sources", []) if x.kind == "product"]
            if s["plan"].intent == "recommend" and products:
                # The model's wording couldn't be verified, but the filtered search results are facts:
                # list them plainly instead of giving up.
                return {"answer": s.get("note", "") + guardrails.extractive(products[:3], s["plan"]),
                        "status": "answered", "fallback": True, "fallback_ids": [p.id for p in products[:3]]}
            return {"answer": s.get("note", "") + guardrails.IDK, "status": "dont_know"}
        return {"answer": s.get("note", "") + v.answer, "status": "answered"}

    def _build(self):
        g = StateGraph(State)
        g.add_node("understand", self.understand)
        g.add_node("canned", self.canned)
        g.add_node("retrieve", self.retrieve)
        g.add_node("generate", self.generate)
        g.add_node("verify", self.check)
        g.add_node("finish", self.finish)
        g.set_entry_point("understand")
        g.add_conditional_edges("understand", self.route_after_understand, {"canned": "canned", "retrieve": "retrieve"})
        g.add_edge("canned", END)
        g.add_edge("retrieve", "generate")
        g.add_edge("generate", "verify")
        g.add_conditional_edges("verify", self.route_after_verify, {"retry": "generate", "finish": "finish"})
        g.add_edge("finish", END)
        return g.compile()

    # ---------- public ----------
    def ask(self, question: str) -> dict[str, Any]:
        trace = Trace(question=question)
        try:
            out = self.graph.invoke({"question": question, "trace": trace})
        except Exception as e:  # never return a stack trace to a shopper
            out = {"answer": "Sorry, something went wrong on my side. Please try again.", "status": "error",
                   "sources": [], "plan": None}
            trace_err = repr(e)
        else:
            trace_err = None
        v: Verdict | None = out.get("verdict")
        used = set(v.citations) if v and out.get("status") == "answered" else set()
        if out.get("fallback"):
            used = set(out.get("fallback_ids", []))
        if out.get("status") == "refused_medical":
            used = {x.id for x in out.get("sources", [])}
        plan = out.get("plan")
        result = {
            "answer": out["answer"],
            "status": out["status"],
            "intent": plan.intent if plan else None,
            "filters": plan.filter_summary() if plan else "",
            "citations": [x.to_dict() | {"title": x.title} for x in out.get("sources", []) if x.id in used],
            "retrieved": [x.id for x in out.get("sources", [])],
            "draft": out.get("draft"),
            "checks": None if not v else {"claims": v.n_claims, "supported": v.n_supported,
                                          "groundedness": round(v.groundedness, 3),
                                          "invalid_citations": v.invalid_citations,
                                          "removed": [c.text for c in v.claims if not c.supported]},
            "attempts": out.get("attempts", 0),
            "fallback": bool(out.get("fallback")),
            "trace_id": trace.trace_id,
            "latency_ms": trace.total_ms,
        }
        tr = trace.to_dict()
        if trace_err:
            tr["error"] = trace_err
        result["trace"] = tr
        trace.save(self.engine.cfg.trace_dir)
        return result
