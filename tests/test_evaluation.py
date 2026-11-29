from glowguide.evaluation import all_found, hit_at, mrr, ndcg_at, precision_at, product_rule_mask


def test_ranking_metrics():
    ranked, gold = ["a", "b", "c", "d"], {"b", "d"}
    assert hit_at(ranked, gold, 1) == 0 and hit_at(ranked, gold, 2) == 1
    assert precision_at(ranked, gold, 4) == 0.5
    assert mrr(ranked, gold) == 0.5
    assert 0 < ndcg_at(ranked, gold, 4) < 1
    assert all_found(ranked, [["x", "a"], ["d"]], 4) == 1 and all_found(ranked, [["x"]], 4) == 0


def test_gold_rule(products):
    rule = {"category": "Moisturizers", "max_price": 30, "fragrance_free": True,
            "concern": {"tags_any": ["Good for: Dryness"], "inci_any": ["CERAMIDE"]}}
    assert products.loc[product_rule_mask(products, rule), "product_id"].tolist() == ["P1"]
