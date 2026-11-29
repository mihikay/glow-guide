"""Loads the data, indexes and models once, and exposes the retrieval tools the agent uses.

Tools (each returns citable Sources):
- search_products: hybrid search over product cards, with hard metadata filters
- mine_reviews: search review snippets, optionally for given products and reviewer skin type
- lookup_ingredient: EU CosIng facts for named ingredients or ingredient families
- get_products: exact product cards (with the full ingredient list) for named products
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from glowguide.config import Settings, settings as default_settings
from glowguide.query import FAMILIES, Catalog, Plan
from glowguide.retrieval.store import Collection, Mode, load_table


@dataclass
class Source:
    id: str
    kind: str            # product | review | ingredient
    title: str
    text: str
    url: str | None = None
    meta: dict = field(default_factory=dict)
    brief: str | None = None   # shorter text for the model's prompt; the full text is used for checking

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "text": self.text}


@dataclass
class SearchConfig:
    """Retrieval switches. The evaluation flips these one at a time (ablations)."""
    mode: Mode = "hybrid_rerank"
    use_filters: bool = True
    expand_concerns: bool = True


class Engine:
    def __init__(self, products: pd.DataFrame, reviews: pd.DataFrame, ingredients: pd.DataFrame,
                 embeddings: dict[str, np.ndarray] | None = None, embedder=None, reranker=None,
                 cfg: Settings = default_settings):
        self.cfg = cfg
        self.embedder = embedder
        self.reranker = reranker
        eq = embedder.query if embedder is not None else None
        emb = embeddings or {}
        self.products = Collection("products", products, "product_id", emb.get("products"), eq)
        self.reviews = Collection("reviews", reviews, "review_id", emb.get("reviews"), eq)
        self.ingredients = Collection("ingredients", ingredients, "ingredient_id", emb.get("ingredients"), eq)
        self.catalog = Catalog(products, ingredients["inci"].tolist())
        self.inci_to_id = dict(zip(ingredients["inci"], ingredients["ingredient_id"]))
        self._review_pid = reviews["product_id"].to_numpy()
        self._review_skin = reviews["skin_type"].fillna("").to_numpy()
        self._review_year = pd.to_datetime(reviews.get("submission_time", pd.Series([None] * len(reviews))), errors="coerce").dt.year.fillna(0).to_numpy()

    # ---------- loading ----------
    @classmethod
    def load(cls, cfg: Settings = default_settings, with_models: bool = True) -> "Engine":
        p = load_table(cfg.processed_dir / "products.parquet")
        r = load_table(cfg.processed_dir / "reviews.parquet")
        i = load_table(cfg.processed_dir / "ingredients.parquet")
        embedder = reranker = None
        emb = {}
        if with_models:
            from glowguide.retrieval.store import Embedder, Reranker

            embedder, reranker = Embedder(cfg.embed_model), Reranker(cfg.rerank_model)
            for name in ("products", "reviews", "ingredients"):
                emb[name] = np.load(cfg.index_dir / f"{name}.npy")
        return cls(p, r, i, emb, embedder, reranker, cfg)

    # ---------- filters ----------
    def product_mask(self, plan: Plan) -> np.ndarray:
        d = self.products.docs
        m = np.ones(len(d), dtype=bool)
        if plan.category:
            m &= (d["category"] == plan.category).to_numpy()
            if plan.subcategory:
                m &= (d["subcategory"] == plan.subcategory).to_numpy()
        if plan.max_price is not None:
            m &= (d["price_usd"] <= plan.max_price).to_numpy()
        if plan.min_price is not None:
            m &= (d["price_usd"] >= plan.min_price).to_numpy()
        if plan.fragrance_free:
            m &= (d["fragrance_free"] == True).to_numpy()  # noqa: E712  (None = unknown, excluded)
        if plan.alcohol_free:
            m &= (d["alcohol_free"] == True).to_numpy()  # noqa: E712
        for t in plan.tags:
            m &= d["tags"].map(lambda ts, t=t: t in ts).to_numpy()
        for fam in plan.include_families:
            rx = re.compile(FAMILIES[fam]["match"])
            m &= d["inci_matched"].map(lambda xs: any(rx.search(x) for x in xs)).to_numpy()
        for fam in plan.exclude_families:
            rx = re.compile(FAMILIES[fam]["match"])
            m &= d["inci_matched"].map(lambda xs: bool(xs) and not any(rx.search(x) for x in xs)).to_numpy()
        if plan.brand:
            m &= (d["brand"] == plan.brand).to_numpy()
        return m

    # ---------- tools ----------
    def search_products(self, plan: Plan, k: int | None = None, sc: SearchConfig = SearchConfig(),
                        timings: dict | None = None) -> list[Source]:
        k = k or self.cfg.top_k
        query = plan.question
        if sc.expand_concerns and plan.concerns:
            query += " " + " ".join(f"good for {c}" for c in plan.concerns)
        mask = self.product_mask(plan) if sc.use_filters else None
        hits = self.products.search(query, sc.mode, mask, k=k, candidates=self.cfg.candidates, rrf_k=self.cfg.rrf_k,
                                    reranker=self.reranker, timings=timings)
        return [self._product_source(h.meta, h.text, plan, brief=True) for h in hits]

    def get_products(self, product_ids: list[str], full_ingredients: bool = True) -> list[Source]:
        out = []
        for pid in product_ids:
            h = self.products.get(pid)
            if h is None:
                continue
            text = h.text
            if full_ingredients and h.meta["inci"]:
                text = re.sub(r"First ingredients: [^.]*(?:\.[^ ][^.]*)*\.", "", text).strip()
                if h.meta["alcohol_free"] is True:
                    text += " No drying alcohol (alcohol denat., ethanol, isopropyl alcohol) on the ingredient label."
                elif h.meta["alcohol_free"] is False:
                    text += " Drying alcohol (alcohol denat., ethanol or isopropyl alcohol) is on the ingredient label."
                text += " Full ingredient list: " + ", ".join(t.title() for t in h.meta["inci"]) + "."
            out.append(self._product_source(h.meta, text))
        return out

    def mine_reviews(self, query: str, product_ids: list[str] | None = None, skin_type: str | None = None,
                     k: int = 4, sc: SearchConfig = SearchConfig(), timings: dict | None = None,
                     recent: bool = False) -> list[Source]:
        mask = None
        if product_ids:
            mask = np.isin(self._review_pid, product_ids)
            if skin_type:
                with_skin = mask & (self._review_skin == skin_type)
                if with_skin.sum() >= 3:      # fall back to all reviewers if too few share the skin type
                    mask = with_skin
        elif skin_type and sc.use_filters:
            mask = self._review_skin == skin_type
        if recent and sc.use_filters:   # "recent reviews": only 2024-2025, unless that leaves too few
            new = (mask if mask is not None else np.ones(len(self._review_year), bool)) & (self._review_year >= 2024)
            if new.sum() >= 3:
                mask = new
        hits = self.reviews.search(query, sc.mode, mask, k=k, candidates=self.cfg.candidates, rrf_k=self.cfg.rrf_k,
                                   reranker=self.reranker, timings=timings)
        return [self._review_source(h.meta, h.text) for h in hits]

    def lookup_ingredient(self, plan: Plan, k: int = 3, sc: SearchConfig = SearchConfig(),
                          timings: dict | None = None) -> list[Source]:
        ids: list[str] = []
        for name in plan.ingredient_terms:
            if name in self.inci_to_id:
                ids.append(self.inci_to_id[name])
        docs = self.ingredients.docs
        for fam in plan.include_families + plan.exclude_families:
            rx = re.compile(FAMILIES[fam]["match"])
            members = docs[docs["inci"].map(lambda x: bool(rx.search(x)))].sort_values("n_products", ascending=False)
            ids += members["ingredient_id"].head(2).tolist()
        ids = list(dict.fromkeys(ids))
        if not ids:  # nothing matched by name: fall back to search
            for h in self.ingredients.search(plan.question, sc.mode, None, k=k, candidates=self.cfg.candidates,
                                             rrf_k=self.cfg.rrf_k, reranker=self.reranker, timings=timings):
                if h.id not in ids:
                    ids.append(h.id)
        out = []
        for i in ids[: max(k, len(ids))][:5]:
            h = self.ingredients.get(i)
            out.append(Source(id=h.id, kind="ingredient", title=f"{h.meta['inci'].title()} (EU CosIng)", text=h.text,
                              url="https://ec.europa.eu/growth/tools-databases/cosing/", meta={"inci": h.meta["inci"]}))
        return out

    # ---------- helpers ----------
    def _product_brief(self, meta: dict, plan: Plan | None) -> str:
        year = " (2025)" if meta.get("source") == "2025" or pd.notna(meta.get("price_2025")) else ""
        bits = [f"{meta['name']} by {meta['brand']}. {meta['category']} > {meta['subcategory']}. "
                f"Price: ${meta['price_usd']:.2f}{year}."]
        if pd.notna(meta.get("rating")):
            bits.append(f"Sephora rating {meta['rating']:.2f}/5 from {int(meta.get('reviews') or 0):,} reviews.")
        if meta["tags"]:
            bits.append("Tags: " + ", ".join(meta["tags"]) + ".")
        if meta["fragrance_free"] is True:
            bits.append("No fragrance/parfum on the ingredient label.")
        elif meta["fragrance_free"] is False:
            bits.append("Fragrance/parfum is on the ingredient label.")
        if plan is not None and plan.include_families:
            rxs = [re.compile(FAMILIES[f]["match"]) for f in plan.include_families]
            found = [x.title() for x in meta["inci_matched"] if any(r.search(x) for r in rxs)]
            if found:
                bits.append("Contains: " + ", ".join(found[:4]) + ".")
        stats = meta.get("skin_stats") or {}
        want = [plan.skin_type] if plan is not None and plan.skin_type else []
        for st in want:
            v = stats.get(st)
            if v and v["n"] >= 20:
                bits.append(f"Reviewers with {st} skin rate it {v['avg_rating']:.1f}/5 ({v['n']:,} reviews).")
        return " ".join(bits)

    def _product_source(self, meta: dict, text: str, plan: Plan | None = None, brief: bool = False) -> Source:
        return Source(id=meta["product_id"], kind="product", title=f"{meta['name']} ({meta['brand']})", text=text,
                      brief=self._product_brief(meta, plan) if brief else None,
                      meta={"price_usd": meta["price_usd"], "rating": meta.get("rating"), "brand": meta["brand"],
                            "name": meta["name"], "category": meta["category"]})

    def _review_source(self, meta: dict, text: str) -> Source:
        return Source(id=meta["review_id"], kind="review",
                      title=f"Review of {meta['name']} ({int(meta['rating'])}/5"
                            + (f", {meta['skin_type']} skin" if isinstance(meta.get("skin_type"), str) else "") + ")",
                      text=text[:900], brief=text[:450], meta={"product_id": meta["product_id"], "rating": meta["rating"]})

    def source_by_id(self, sid: str) -> Source | None:
        if sid.startswith("I"):
            return self._ingredient_source(sid)
        if "-R" in sid:
            h = self.reviews.get(sid)
            return self._review_source(h.meta, h.text) if h else None
        got = self.get_products([sid])
        return got[0] if got else None

    def _ingredient_source(self, sid: str) -> Source | None:
        h = self.ingredients.get(sid)
        if h is None:
            return None
        return Source(id=h.id, kind="ingredient", title=f"{h.meta['inci'].title()} (EU CosIng)", text=h.text)
