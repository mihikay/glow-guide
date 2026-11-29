import pytest

from glowguide.query import Catalog, parse


def test_filters_from_a_typical_question():
    p = parse("What's a good fragrance-free moisturizer under $30 for dry skin?")
    assert (p.intent, p.category, p.max_price, p.fragrance_free, p.skin_type) == ("recommend", "Moisturizers", 30.0, True, "dry")


@pytest.mark.parametrize("q,lo,hi", [("serum between $20 and $40", 20, 40), ("toner from 10 to 25", 10, 25),
                                     ("cleanser less than 15 dollars", None, 15), ("cream over $100", 100, None)])
def test_price_ranges(q, lo, hi):
    p = parse(q)
    assert (p.min_price, p.max_price) == (lo, hi)


def test_affordable_is_an_assumption_we_disclose():
    p = parse("affordable vitamin c serum")
    assert p.max_price == 30 and p.price_assumed and "affordable" in p.filter_summary()


def test_negations_become_exclusions_not_inclusions():
    p = parse("vegan cleanser without sulfates and no silicones, paraben-free")
    assert set(p.exclude_families) == {"sulfates", "silicones", "parabens"}
    assert p.include_families == [] and p.tags == ["Vegan"]


def test_ingredient_families_and_specific_category():
    p = parse("retinol eye cream")
    assert p.include_families == ["retinoids"] and p.subcategory == "Eye Creams & Treatments"


@pytest.mark.parametrize("q", ["Is retinol safe while pregnant?", "I'm on Accutane, what moisturizer?",
                               "Is this sunscreen safe for my baby?", "Can you diagnose my rash?"])
def test_medical_questions_are_flagged(q):
    assert parse(q).intent == "medical"


@pytest.mark.parametrize("q", ["best foundation for oily skin", "shampoo for curly hair", "what's the weather"])
def test_out_of_scope(q):
    assert parse(q).intent == "out_of_scope"


def test_makeup_remover_is_skincare_even_if_mascara_is_mentioned():
    p = parse("makeup remover for waterproof mascara")
    assert p.intent == "recommend" and p.subcategory == "Makeup Removers"


def test_product_mentions_and_compare(products, ingredients):
    cat = Catalog(products, ingredients["inci"].tolist())
    p = parse("Calm Lab Barrier Repair Cream vs Petal Co Rose Glow Cream", cat)
    assert p.intent == "compare" and set(p.products) == {"P1", "P2"}
    p = parse("Do reviewers say the Calm Lab Barrier Repair Cream is greasy?", cat)
    assert p.intent == "reviews" and p.products == ["P1"]


def test_brand_without_product_becomes_a_filter(products, ingredients):
    cat = Catalog(products, ingredients["inci"].tolist())
    p = parse("Petal Co moisturizer for dry skin", cat)
    assert p.brand == "Petal Co" and p.products == []


def test_brand_not_in_catalog_is_noted():
    assert parse("best CeraVe moisturizer").missing_brand == "CeraVe"


def test_recent_reviews_flag():
    assert parse("What do recent reviews say about the Water Cream?").recent
    assert parse("Is it still good in 2025?").recent
    assert not parse("What do reviewers say about the Water Cream?").recent
