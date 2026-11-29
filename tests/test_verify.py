from conftest import FakeNLI

from glowguide.agent.verify import parse_citations, split_claims, verify

SOURCES = {
    "P1": "Barrier Repair Cream by Calm Lab. Price: $24.00. Tags: Good for: Dryness, Vegan.",
    "P1-R1": "This cream saved my dry flaky skin, no scent at all.",
}


def test_citation_parsing():
    assert parse_citations("Nice [P1, P1-R1] and [I37595].") == ["P1", "P1-R1", "I37595"]
    assert parse_citations("Bad [see above]") == []


def test_bullets_and_sentences_become_claims():
    assert split_claims("- One thing [P1]. Another thing [P2].\n2) Third") == ["One thing [P1].", "Another thing [P2].", "Third"]


def test_supported_claim_kept_unsupported_removed():
    draft = ("Barrier Repair Cream costs $24.00 and is tagged vegan [P1].\n"
             "It cures eczema in three days [P1].")
    v = verify(draft, SOURCES, FakeNLI(), threshold=0.6)
    assert v.n_claims == 2 and v.n_supported == 1
    assert "cures eczema" not in v.answer and "[P1]" in v.answer


def test_made_up_citation_is_flagged():
    v = verify("Barrier Repair Cream costs $24.00 [P999].", SOURCES, FakeNLI(), threshold=0.6)
    assert v.invalid_citations == ["P999"]
    assert v.claims[0].repaired  # the claim itself is true, so the right citation is attached instead


def test_wrong_price_fails_the_number_check():
    v = verify("Barrier Repair Cream by Calm Lab costs $19.00 [P1].", SOURCES, FakeNLI(), threshold=0.3)
    assert v.n_supported == 0 and "number" in v.claims[0].reason


def test_filler_sentences_are_not_claims():
    v = verify("Here are some options:\n- Reviewers say it saved dry flaky skin [P1-R1].", SOURCES, FakeNLI(), threshold=0.6)
    assert v.n_claims == 1 and v.n_supported == 1
    assert v.answer == "- Reviewers say it saved dry flaky skin [P1-R1]."


def test_citation_phrases_are_cleaned_up():
    v = verify("Reviewers say it saved dry flaky skin, as seen in [P1-R1].", SOURCES, FakeNLI(), threshold=0.6)
    assert v.answer == "- Reviewers say it saved dry flaky skin [P1-R1]."


def test_line_citations_apply_to_each_sentence_and_orphans_are_dropped():
    draft = "Calm Lab Barrier Repair Cream cures eczema overnight, permanently. It costs $24.00. [P1]"
    v = verify(draft, SOURCES, FakeNLI(), threshold=0.6)
    assert v.n_supported == 0 and v.claims[1].reason == "depends on a removed sentence"


def test_product_mention_counts_as_supported():
    v = verify("I recommend the Barrier Repair Cream by Calm Lab [P1].", SOURCES, FakeNLI(), threshold=0.99)
    assert v.n_supported == 1 and v.claims[0].reason == "product named in source"


def test_angle_bracket_citations_are_understood():
    assert parse_citations("Nice [<P1>] and [<P1-R1>].") == ["P1", "P1-R1"]


def test_lists_of_copied_facts_are_supported_literally():
    class Never:
        def entailment(self, pairs):
            return [0.0] * len(pairs)

    ok = verify("Barrier Repair Cream by Calm Lab, $24.00, is tagged Good for: Dryness and Vegan [P1].", SOURCES, Never())
    assert ok.n_supported == 1 and ok.claims[0].reason.startswith("every fact")
    bad = verify("Barrier Repair Cream by Calm Lab, $24.00, is tagged Good for: Acne and Vegan [P1].", SOURCES, Never())
    assert bad.n_supported == 0


def test_numbers_with_thousands_separators_match():
    from glowguide.agent.verify import _numbers_ok

    assert _numbers_ok("rated 4.35/5 from 16,118 reviews", ["Rating 4.35/5 (16,118 reviews)"])
    assert not _numbers_ok("rated 4.35/5 from 17,118 reviews", ["Rating 4.35/5 (16,118 reviews)"])


def test_split_keeps_abbreviations_and_strips_bold():
    from glowguide.agent.verify import split_lines

    lines = split_lines("- **T.L.C. Framboos** is a serum [P1]. Reviewers like it [P1-R1].")
    assert lines == [["T.L.C. Framboos is a serum [P1].", "Reviewers like it [P1-R1]."]]


def test_repair_stays_within_the_bullets_product():
    from glowguide.agent.verify import verify

    class KeywordNLI:
        def entailment(self, pairs):
            return [1.0 if any(w in src and w in claim for w in ("greasy", "Serum One")) else 0.0 for src, claim in pairs]

    sources = {"P1": "Serum One by Brand A. Price $10.", "P2": "Toner Two by Brand B. Price $20.",
               "P2-R1": "Review of Toner Two by Brand B, 1/5 stars. Very greasy."}
    v = verify("- Serum One by Brand A costs $10. One reviewer says it is greasy.", sources, KeywordNLI())
    assert "[P1]" in v.answer and "P2-R1" not in v.answer


def test_tags_must_be_on_the_card_and_placeholders_are_dropped():
    from glowguide.agent.verify import verify

    class YesNLI:
        def entailment(self, pairs):
            return [1.0] * len(pairs)

    sources = {"P1": "Mask One by Brand A. Price: $45.00. Tags: Best for Dry Skin, Good for: Dryness, Fragrance Free."}
    ok = verify("- Mask One by Brand A, $45, is tagged Best for Dry Skin, Dryness [P1].", sources, YesNLI())
    bad = verify("- Mask One by Brand A, $45, is tagged Best for Dry Skin, Hyaluronic Acid [P1].", sources, YesNLI())
    tmpl = verify("- The EU limit is 1% for PRODUCT TYPE [P1].", sources, YesNLI())
    assert ok.claims[0].supported and not bad.claims[0].supported and not tmpl.claims[0].supported


def test_leading_product_citation_becomes_the_product():
    from glowguide.agent.verify import strip_citations

    assert strip_citations("[P1-R5][P1] contains hyaluronic acid.") == "The product contains hyaluronic acid."
    assert strip_citations("[P1-R5] and [P1-R2] also say it stings.") == "Reviewers also say it stings."
