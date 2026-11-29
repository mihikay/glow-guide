import numpy as np

from glowguide.engine import SearchConfig
from glowguide.query import parse
from glowguide.retrieval.store import rrf
from glowguide.retrieval.text import tokenize


def test_tokenizer_drops_stopwords_and_plurals():
    assert tokenize("The serums for breakouts") == ["serum", "breakout"]


def test_rrf_rewards_items_ranked_well_by_both_lists():
    fused = rrf([[1, 2, 3], [3, 1, 4]], k=60)
    assert [i for i, _ in fused][:2] == [1, 3]
    assert {i for i, _ in fused} == {1, 2, 3, 4}


def test_filters_are_hard_constraints(engine):
    plan = parse("moisturizer under $30 without fragrance", engine.catalog)
    for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
        hits = engine.search_products(plan, k=5, sc=SearchConfig(mode=mode))
        assert [h.id for h in hits] == ["P1"], mode


def test_ingredient_include_and_exclude(engine):
    assert [h.id for h in engine.search_products(parse("serum with retinol"), k=5)] == ["P5"]
    ids = {h.id for h in engine.search_products(parse("moisturizer without drying alcohol, fragrance-free ok"), k=5)}
    assert "P2" not in ids


def test_no_filters_ablation_can_return_off_constraint_products(engine):
    plan = parse("moisturizer under $30", engine.catalog)
    ids = [h.id for h in engine.search_products(plan, k=5, sc=SearchConfig(use_filters=False))]
    assert "P2" in ids  # $68: only filtered out when filters are on


def test_reviews_restricted_to_product_and_skin_type(engine):
    hits = engine.mine_reviews("greasy breakouts", ["P1"], "oily", k=3)
    assert all(h.meta["product_id"] == "P1" for h in hits)
    assert hits[0].id == "P1-R2"


def test_empty_filter_result_returns_nothing(engine):
    plan = parse("sunscreen under $5", engine.catalog)
    assert engine.search_products(plan, k=5) == []


def test_ingredient_lookup_by_name(engine):
    plan = parse("what does phenoxyethanol do?", engine.catalog)
    assert engine.lookup_ingredient(plan, k=1)[0].id == "I36522"


def test_dense_scores_are_cosine(engine):
    s = engine.products.dense_scores("ceramide cream")
    assert s.shape == (5,) and np.all(s <= 1.0001)
