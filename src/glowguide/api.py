"""HTTP API for the advisor.

    uvicorn glowguide.api:app --port 8000

Endpoints
    POST /chat                 ask a question, get a grounded answer with citations and a trace id
    POST /search               retrieval only (products, reviews or ingredients), handy for debugging and for
                               retailers who want search without generation
    GET  /products/{id}        one product card
    GET  /ingredients/{name}   EU CosIng facts for an ingredient
    GET  /traces/{trace_id}    the full trace of an earlier request
    GET  /health               readiness of data, models and the local LLM
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from glowguide import __version__
from glowguide.config import settings
from glowguide.engine import SearchConfig
from glowguide.query import parse
from glowguide.tracing import find_trace


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["fragrance-free moisturizer under $30 for dry skin"])
    include_trace: bool = False


class Citation(BaseModel):
    id: str
    kind: str
    title: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    status: Literal["answered", "refused_medical", "out_of_scope", "dont_know", "error"]
    intent: str | None
    filters: str
    citations: list[Citation]
    checks: dict | None
    fallback: bool = False
    trace_id: str
    latency_ms: float
    trace: dict | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    collection: Literal["products", "reviews", "ingredients"] = "products"
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    k: int = Field(6, ge=1, le=25)
    use_filters: bool = True


@lru_cache(maxsize=1)
def get_advisor():
    """Built once per process. Tests override this dependency with a fake."""
    from glowguide.agent.graph import Advisor
    from glowguide.agent.verify import NLIScorer
    from glowguide.engine import Engine
    from glowguide.llm import OllamaLLM

    engine = Engine.load(settings)
    return Advisor(engine, OllamaLLM(), NLIScorer(settings.nli_model))


app = FastAPI(title="Glow Guide", version=__version__,
              description="Skincare advisor grounded in Sephora products, reviews and EU CosIng ingredient facts.")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, advisor=Depends(get_advisor)):
    out = advisor.ask(req.question)
    if not req.include_trace:
        out["trace"] = None
    return out


@app.post("/search")
def search(req: SearchRequest, advisor=Depends(get_advisor)):
    eng = advisor.engine
    sc = SearchConfig(mode=req.mode, use_filters=req.use_filters)
    t0 = time.perf_counter()
    timings: dict = {}
    if req.collection == "products":
        plan = parse(req.query, eng.catalog)
        hits = eng.search_products(plan, k=req.k, sc=sc, timings=timings)
        filters = plan.filter_summary() if req.use_filters else ""
    elif req.collection == "reviews":
        hits, filters = eng.mine_reviews(req.query, k=req.k, sc=sc, timings=timings), ""
    else:
        hits = eng.ingredients.search(req.query, req.mode, None, k=req.k, reranker=eng.reranker, timings=timings)
        hits, filters = [eng.source_by_id(h.id) for h in hits], ""
    return {"query": req.query, "filters": filters, "timings_ms": timings,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": [h.to_dict() | {"title": h.title} for h in hits]}


@app.get("/products/{product_id}")
def product(product_id: str, advisor=Depends(get_advisor)):
    got = advisor.engine.get_products([product_id])
    if not got:
        raise HTTPException(404, "Unknown product id")
    return got[0].to_dict() | {"title": got[0].title, **{k: v for k, v in got[0].meta.items() if k != "category"}}


@app.get("/ingredients/{name}")
def ingredient(name: str, advisor=Depends(get_advisor)):
    eng = advisor.engine
    match = eng.catalog.find_ingredients(name.upper()) or [n for n in eng.inci_to_id if n == name.upper()]
    if not match:
        raise HTTPException(404, "Ingredient not found in the catalog's CosIng facts")
    return eng.source_by_id(eng.inci_to_id[match[0]]).to_dict()


@app.get("/traces/{trace_id}")
def trace(trace_id: str):
    t = find_trace(settings.trace_dir, trace_id)
    if t is None:
        raise HTTPException(404, "Trace not found")
    return t


@app.get("/health")
def health(advisor=Depends(get_advisor)):
    eng = advisor.engine
    llm_ok = advisor.llm.healthy() if hasattr(advisor.llm, "healthy") else True
    return {"status": "ok" if llm_ok else "degraded", "version": __version__, "llm": getattr(advisor.llm, "model", None),
            "llm_reachable": llm_ok, "products": len(eng.products), "reviews": len(eng.reviews),
            "ingredients": len(eng.ingredients)}
