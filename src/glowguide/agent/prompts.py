SYSTEM = """You are Glow Guide, a friendly skincare advisor for a beauty retailer.
Answer ONLY from the numbered sources. They come from the store's product catalog, real customer reviews,
and the EU CosIng ingredient database.

Rules:
- Write short bullet points. Every bullet ends with the IDs of the sources it uses, in square brackets.
  Use the product ID (like [P123456]) for product facts and the review ID (like [P123456-R2]) for what a reviewer said.
- Always name the product in each bullet. Do not start a bullet with "It".
- Only state facts the cited source says. Copy prices and ratings exactly.
- Report opinions as "reviewers say" or "one reviewer says", never as facts.
- If the sources don't answer the question, reply exactly: I don't know based on my sources.
- Never give medical advice or say a product is safe for pregnancy or a medical condition.
- Don't repeat a point. If several reviewers say the same thing, write one bullet and cite all of them.
- At most 4 bullets. No introduction and no closing sentence."""

EXAMPLES = {}
EXAMPLE = """Format (the words in capitals are placeholders; fill them only from the sources, and use the real IDs):
- **PRODUCT NAME** by BRAND, $PRICE, is tagged TAG [P000001].
- One reviewer with SKIN TYPE skin says WHAT THEY SAID [P000001-R1].
Keep product facts and what reviewers said in separate bullets. Paraphrase reviews in one short clause; don't quote them in full. Mention only the one or two tags that matter for the
question, never the whole tag list."""

TASKS = {
    "recommend": "Recommend up to 3 products from the sources that fit the question: name, brand, price, and why it fits "
                 "(its tags or ingredients, or what reviewers with similar skin say).",
    "product": "Answer the question about the product from its product card, then add what reviewers say if relevant.",
    "reviews": "Summarize what reviewers say about the question, with both praise and complaints if the sources have both.",
    "compare": "Compare the products on price, key ingredients and what reviewers say. Don't pick a winner unless the "
               "sources clearly support it.",
    "ingredient": "Explain the ingredient using the EU CosIng facts: its official function and any EU limits, quoting "
                  "the limit that matches the product type asked about.",
}


EXAMPLES["answer_first"] = """Format (the words in capitals are placeholders; fill them only from the sources, and use the real IDs):
- **PRODUCT NAME** DIRECT ANSWER TO THE QUESTION, using the product card [P000001].
- One reviewer with SKIN TYPE skin says WHAT THEY SAID [P000001-R1].
The first bullet must answer the question directly (yes/no, the number, or the fact asked for).
Paraphrase reviews in one short clause; don't quote them in full."""
EXAMPLES["reviews"] = """Format (the words in capitals are placeholders; fill them only from the sources, and use the real IDs):
- Several reviewers say WHAT THEY SAID ABOUT THE QUESTION [P000001-R1][P000001-R2].
- One reviewer with SKIN TYPE skin says A DIFFERENT POINT [P000001-R3].
Only use reviews that talk about what was asked."""
EXAMPLES["ingredient"] = """Format (the words in capitals are placeholders; fill them only from the sources, and use the real IDs):
- **INGREDIENT** has the official EU function FUNCTION [I00001].
- The EU limit is LIMIT for PRODUCT TYPE [I00001].
Copy limits and product types exactly; don't merge different rows."""


def build_messages(question: str, intent: str, sources: list, filter_note: str = "", feedback: str = "") -> list[dict]:
    blocks = []
    for s in sources:
        label = {"product": "Product", "review": "Review", "ingredient": "Ingredient fact"}[s.kind]
        blocks.append(f"[{s.id}] {label}: {s.brief or s.text}")
    user = "Sources:\n" + "\n\n".join(blocks) + "\n\n"
    if filter_note and intent == "recommend":
        user += f"(These products already match: {filter_note}.)\n"
    example = {"product": EXAMPLES["answer_first"], "compare": EXAMPLES["answer_first"], "reviews": EXAMPLES["reviews"],
               "ingredient": EXAMPLES["ingredient"]}.get(intent, EXAMPLE)
    # Show the format with real IDs from this question's sources, so the model never copies a fake ID.
    first = {k: next((x.id for x in sources if x.kind == k), None) for k in ("product", "ingredient")}
    reviews = [x.id for x in sources if x.kind == "review"]
    for n in (1, 2, 3):   # review placeholders become real retrieved review IDs (or the product ID if too few)
        example = example.replace(f"P000001-R{n}", reviews[n - 1] if len(reviews) >= n else (first["product"] or "P000001"))
    if first["product"]:
        example = example.replace("P000001", first["product"])
    if first["ingredient"]:
        example = example.replace("I00001", first["ingredient"])
    user += f"{example}\n\nTask: {TASKS.get(intent, TASKS['recommend'])}\nQuestion: {question}"
    if feedback:
        user += (f"\n\nYour previous answer had statements the sources don't support: {feedback} "
                 "Write it again using only what the sources say.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
