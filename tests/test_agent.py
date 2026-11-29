from conftest import FakeLLM, FakeNLI

from glowguide.agent.graph import Advisor


def make(engine, replies):
    llm = FakeLLM(replies)
    return Advisor(engine, llm, FakeNLI()), llm


def test_medical_question_is_refused_without_calling_the_model(engine):
    adv, llm = make(engine, [])
    out = adv.ask("Is retinol safe while pregnant?")
    assert out["status"] == "refused_medical" and llm.calls == []
    assert "medical advice" in out["answer"] and "pregnancy" in out["answer"]


def test_out_of_scope(engine):
    adv, llm = make(engine, [])
    out = adv.ask("best foundation for oily skin")
    assert out["status"] == "out_of_scope" and llm.calls == []


def test_grounded_recommendation_with_citations(engine):
    adv, llm = make(engine, ["- Barrier Repair Cream by Calm Lab costs $24.00 and is tagged Good for: Dryness [P1]."])
    out = adv.ask("fragrance-free moisturizer under $30 for dry skin")
    assert out["status"] == "answered"
    assert [c["id"] for c in out["citations"]] == ["P1"]
    assert out["filters"].startswith("Moisturizers") and out["checks"]["groundedness"] == 1.0
    assert {s["name"] for s in out["trace"]["spans"]} >= {"understand", "retrieve", "generate", "verify"}


def test_unsupported_answer_retries_then_says_dont_know(engine):
    adv, llm = make(engine, ["It reverses wrinkles overnight and heals scars [P2].", "It is clinically proven to cure acne [P2]."])
    out = adv.ask("Do reviewers say the Calm Lab Barrier Repair Cream is greasy?")
    assert len(llm.calls) == 2                 # one retry with feedback
    assert "previous answer had statements" in llm.calls[1][1]["content"]
    assert out["status"] == "dont_know" and out["citations"] == []


def test_brand_not_in_catalog_note(engine):
    adv, _ = make(engine, ["Barrier Repair Cream by Calm Lab costs $24.00 [P1]."])
    out = adv.ask("best CeraVe moisturizer under $30")
    assert out["answer"].startswith("CeraVe isn't sold in this catalog")


def test_model_failure_returns_a_friendly_error(engine):
    class Broken:
        model = "broken"

        def chat(self, *a, **k):
            raise TimeoutError("model timed out")

    out = Advisor(engine, Broken(), FakeNLI()).ask("moisturizer for dry skin")
    assert out["status"] == "error" and "try again" in out["answer"] and "timed out" in out["trace"]["error"]


def test_recommend_falls_back_to_plain_product_list_when_wording_fails(engine):
    adv, llm = make(engine, ["It reverses wrinkles overnight and heals scars [P1].", "It is clinically proven to cure acne [P1]."])
    out = adv.ask("fragrance-free moisturizer under $30")
    assert out["status"] == "answered" and out["fallback"]
    assert "Barrier Repair Cream" in out["answer"] and [c["id"] for c in out["citations"]] == ["P1"]
