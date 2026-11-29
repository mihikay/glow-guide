import pandas as pd

from glowguide.pipeline.ingredients import CosIng, parse_ingredients


def test_parenthesised_aliases_do_not_split():
    assert parse_ingredients("['Water (Aqua, Eau), Glycerin, Niacinamide, Phenoxyethanol']") == [
        "WATER", "GLYCERIN", "NIACINAMIDE", "PHENOXYETHANOL"]


def test_numbers_percent_and_stars_are_cleaned():
    toks = parse_ingredients("['Sulfur 3%, 1,2-Hexanediol, Aloe Barbadensis Leaf Juice*, Citric Acid.']")
    assert toks == ["SULFUR", "1,2-HEXANEDIOL", "ALOE BARBADENSIS LEAF JUICE", "CITRIC ACID"]


def test_sets_take_every_full_list_and_skip_headers():
    raw = "['Cleanser:', 'Aqua, Glycerin, Coco-Glucoside, Citric Acid', 'Cream:', 'Aqua, Squalane, Glycerin, Ceramide NP']"
    assert parse_ingredients(raw) == ["AQUA", "GLYCERIN", "COCO-GLUCOSIDE", "CITRIC ACID", "SQUALANE", "CERAMIDE NP"]


def test_empty_values():
    assert parse_ingredients(float("nan")) == []
    assert parse_ingredients("") == []


def test_cosing_matching_with_aliases():
    recs = pd.DataFrame({"ref": ["1", "2", "3", "4"], "description": "", "restriction": "", "function": "x"},
                        index=["AQUA", "PARFUM", "BUTYL METHOXYDIBENZOYLMETHANE", "ALCOHOL DENAT."])
    c = CosIng(recs, {})
    assert c.match("WATER/AQUA/EAU") == "AQUA"
    assert c.match("FRAGRANCE") == "PARFUM"
    assert c.match("AVOBENZONE") == "BUTYL METHOXYDIBENZOYLMETHANE"
    assert c.match("ALCOHOL DENAT") == "ALCOHOL DENAT."
    assert c.match("UNOBTAINIUM") is None
