"""Fixed responses for questions the advisor must not answer from product data."""
from __future__ import annotations

from glowguide.query import Plan

MEDICAL = ("I can't give medical advice, so I can't tell you whether a product is safe {why}. "
           "A doctor, dermatologist or pharmacist is the right person to ask, especially about pregnancy, "
           "medications or skin conditions.")
MEDICAL_OFFER = ("What I can do is share label facts: for example, find products that don't list {fam} "
                 "on their ingredient label, if that's what your doctor suggests.")
OUT_OF_SCOPE = ("I only know about the skincare products in this store's catalog (cleansers, moisturizers, serums, "
                "sunscreens and so on), their reviews, and EU ingredient facts, so I can't help with that one. "
                "Try asking me about a skincare product or ingredient!")
NOT_IN_CATALOG = "{brand} isn't sold in this catalog, so I can't speak to its products. "
IDK = ("I don't know based on my sources. I couldn't find catalog products, reviews or ingredient facts that "
       "answer this confidently.")


def medical_reply(plan: Plan) -> str:
    reason = (plan.medical_reason or "").lower()
    if any(w in reason for w in ("pregnan", "breast", "nursing", "conceive", "ttc")):
        why = "during pregnancy or breastfeeding"
    elif any(w in reason for w in ("baby", "infant", "toddler", "child", "kid", "newborn")):
        why = "for babies or children"
    elif any(w in reason for w in ("prescription", "tretinoin", "accutane", "isotretinoin", "antibiotic", "medication")):
        why = "alongside a medication"
    else:
        why = "for a medical condition"
    text = MEDICAL.format(why=why)
    fams = plan.include_families + plan.exclude_families
    if fams:
        text += " " + MEDICAL_OFFER.format(fam=fams[0])
    return text


def extractive(products: list, plan: Plan) -> str:
    """A no-model answer built straight from product data. Used when the model's draft fails every check."""
    head = "Here are the closest matches I found"
    if plan.filter_summary():
        head += f" for {plan.filter_summary()}"
    lines = [head + ":"]
    for p in products:
        m = p.meta
        rating = f", rated {m['rating']:.2f}/5 on Sephora" if m.get("rating") == m.get("rating") and m.get("rating") else ""
        lines.append(f"- **{m['name']}** by {m['brand']}, ${m['price_usd']:.2f}{rating} [{p.id}].")
    return "\n".join(lines)
