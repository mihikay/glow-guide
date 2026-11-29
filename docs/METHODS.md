# Methods

The details behind the README: data, how each piece works, and the choices I made along the way.

## 1. Data

| Source | What it contains | License | How it's fetched |
|---|---|---|---|
| Sephora Products and Skincare Reviews (Nady Inky, Kaggle) | 8,494 products (2,420 skincare), 1,094,411 skincare reviews from 2008 to 2023 | CC BY 4.0 | Kaggle CLI if available, otherwise a public Hugging Face copy |
| Sephora Skincare Reviews & Sentiment (Natasha Messier, Kaggle) | 18,554 unique reviews, mostly skincare (40,234 rows before removing repeats), 75% from 2025, latest October 2025; prices and ratings as of 2025 | MIT | Public Hugging Face copy |
| EU CosIng database exports (European Commission, 13/09/2024) | 30,079 ingredient names with official functions; Annex III (restricted) and Annex V (preservatives) conditions | Commission reuse policy (reuse allowed with attribution) | Hugging Face copy of the official export files |

Every file is checked against a pinned SHA-256 in `src/glowguide/pipeline/download.py`, so the analysis always
runs on byte-identical data. The Sephora product file from the Hugging Face copy matches the Kaggle file used in my
dupe-finder project exactly.

**What I checked before building**
- Reviews only exist for skincare (every one of the 1.09M reviews maps to a skincare product), so the advisor is
  skincare-only. 97% of skincare products have at least one review and 80% have 20 or more.
- 99.9% of reviews have text; 90% list the reviewer's skin type (dry, oily, combination, normal); 2,000 empty or
  duplicate reviews were dropped.
- 89% of skincare products have an ingredient list. After parsing and an alias table, 96.9% of label ingredient
  tokens match a CosIng name (median product: 100%).
- I looked for an open, trustworthy source on pregnancy or medical safety of ingredients and didn't find one with
  a license I could use. That's why medical questions are refused instead of answered (section 5).

**Adding the 2025 reviews.** The 2023 dataset is large and detailed but ends in early 2023, so a smaller 2025
dataset is layered on top. Its file repeats each review once per marketing label (vegan, clean, ...), so 40,234 rows
are really 18,554 reviews. It has no ingredient lists and no reviewer skin types, so it adds to the catalog rather
than replacing it:
- *Matching products.* 588 of its products match a 2023 listing: 546 by exact brand and name, and 42 whose names
  differ only in words the site adds or drops ("Refillable", "Face", "PA+++"). A swap of product type ("Serum" vs
  "Cream", "Mask" vs "Treatment") never counts as a match, and minis only match minis. All 42 inexact matches were
  checked by hand (`eval/recent_matches.csv`). Matched products get their 2025 reviews, their 2025 price (used by
  the price filters) and their 2025 rating, with the 2023 values kept on the card.
- *New products.* 908 skincare products appear only in the 2025 data (rhode, for example). They get a card with
  price, rating, Sephora's labels and description, and a plain note that the ingredient list isn't available, so
  they never pass a "fragrance-free" or "without silicones" filter.
- *Renamed products stay separate.* Some new products are 2023 products under a new name ("Niacinamide 10% + Zinc
  1% Serum for Oily Skin"). Merging them would need looser matching, which the hand check showed merges different
  products too, so they stay as separate listings, and the parser prefers the listing with a full ingredient card.
- *Recent reviews.* Every review now carries its month and year. Asking about "recent reviews", "lately" or "2025"
  limits review search to 2024 and 2025.

**What gets indexed**
- *Product cards* (3,328: 2,420 from 2023 and 908 added from 2025): name, brand, category, price, size, Sephora rating, merchandising tags, a
  label-based fragrance note, the first ingredients, and average rating by reviewer skin type computed from all
  1.09M reviews.
- *Review snippets* (66,088): up to 25 per product from 2023, chosen by helpful votes, with up to 30% of slots
  reserved for the most helpful critical reviews (1 or 2 stars) so complaints are findable too, plus all 14,574
  usable reviews from the 2025 data. Reviewer IDs are dropped.
- *Ingredient facts* (3,581): one per CosIng entry that appears on at least one label, with the official function,
  EU limits paired with the product types they apply to, and how many catalog products contain it.

**Derived label facts.** "Fragrance-free" means no fragrance, parfum or aroma appears on the ingredient label.
"Alcohol-free" means no denatured, ethyl or isopropyl alcohol on the label (fatty alcohols like cetyl alcohol are
fine). Products without an ingredient list count as unknown and are excluded when these filters are on.

## 2. Query understanding

`src/glowguide/query.py` turns a question into a plan: intent (recommend, product, reviews, compare, ingredient,
medical, out of scope), price range, category, skin type, merchandising tags, ingredient families to include or
exclude ("without silicones"), named products and brands. It's rule-based on purpose: rules are instant, never
invent a filter, are easy to unit test, and their accuracy is measured separately (section 6).

Named products are the hard part: "Kiehl's Ultra Facial Cream" has to land on *Ultra Facial Moisturizing Cream
with Squalane*, not the cleanser, the toner or the mini. The matcher scores each listing of a named brand by how
much of the question's wording its name covers (weighted by how rare each word is), prefers full-size listings
over minis and sets unless asked, and uses popularity to break ties. In "X vs Y" questions each brand is only
matched against its own half of the sentence. Brands that aren't in the catalog (CeraVe, La Roche-Posay and a few
others) are detected so the advisor can say so.

## 3. Retrieval

Each collection supports four modes:
- **BM25**: classic keyword search (good at exact words like "squalane" or a product name).
- **Dense**: meaning-based search with a small local embedding model (BAAI/bge-small-en-v1.5), so "won't feel
  heavy" can match "lightweight".
- **Hybrid**: both lists combined with reciprocal rank fusion (each list votes 1/(60 + rank) for its results),
  which sidesteps the fact that the two scores aren't on the same scale.
- **Hybrid + rerank**: the top 40 fused candidates are re-scored by a cross-encoder
  (cross-encoder/ms-marco-MiniLM-L-6-v2), which reads the question and each candidate together.

Filters are applied as a mask on the full score vectors *before* ranking, so a $68 cream can never sneak into an
"under $30" answer. Shopper concerns ("acne", "dark spots") are added to the search text instead of being hard
filters, because merchandising tags are incomplete.

## 4. The agent

The agent is a LangGraph state machine: understand, guard, retrieve, generate, verify, finish. The intent decides
which tools run:

| Intent | Tools |
|---|---|
| recommend | `search_products` (filtered, top 5) then `mine_reviews` for the top 3, plus `lookup_ingredient` if an ingredient was asked for |
| product | `get_products` (full ingredient list) + `mine_reviews` scoped to that product |
| reviews | `get_products` + `mine_reviews` (6 per product, scoped to the reviewer's skin type when given) |
| compare | `get_products` for each + 2 reviews each |
| ingredient | `lookup_ingredient` by name or family, search only as a fallback |
| medical / out of scope | none: a fixed reply, no model call |

I chose routing over free-form tool calling because a 3B model on a CPU is unreliable at picking tools and every
extra model call costs 10 to 30 seconds. The model's only job is writing the answer from sources it's handed.

**Generation.** Qwen 2.5 3B through Ollama, temperature 0, with a prompt that asks for short bullets, each ending
with the source IDs it uses, opinions attributed to reviewers, exact prices, and "I don't know based on my
sources" when the sources don't answer. The prompt shows the format with placeholders and the real source IDs of the current question; an early version used a realistic
example sentence and the model copied it into answers, which the checker caught.

**Verification.** `src/glowguide/agent/verify.py`:
1. Split the draft into sentences; a sentence without its own citation inherits its bullet's citations.
2. Drop citations to IDs that were never retrieved, and record them as made-up citations.
3. Check each sentence with an NLI model (cross-encoder/nli-deberta-v3-base: "does this source support this
   sentence?") against its cited sources. A review citation also brings in that product's card, so a price
   mentioned next to a review quote is still checkable. Long sources are checked in overlapping chunks.
4. Exact checks the NLI model is bad at: any number (price, rating, percent, review count) must literally appear in
   a cited source; tags listed after "is tagged" must appear word for word on a cited product card; and a sentence
   that still contains the format example's capitalised placeholders ("PRODUCT TYPE") is dropped.
5. Remove unsupported sentences, plus any "It..." sentence that depended on a removed one. Exact repeats are
   removed too.
6. If less than half the sentences survive, retry once with the failed sentences as feedback.
7. If nothing survives: for recommendations, fall back to a plain list of the filtered products (facts straight
   from the catalog, no model wording); otherwise answer "I don't know based on my sources."

I compared the small (xsmall) and base NLI models on hand-picked pairs before settling: the small model accepted
a wrong EU limit for salicylic acid (0.54) and rejected the right one (0.45); the base model got both right
(0.28 and 0.91) at about twice the cost.

## 5. Guardrails

Medical questions are caught by rules (pregnancy, breastfeeding, prescriptions, diagnosis, rashes, allergic
reactions, babies and children, "is it safe for/during") and get a fixed reply that points to a doctor or
pharmacist, plus the ingredient's official EU function if one was named, and an offer to filter by label. Makeup,
hair, fragrance and non-beauty questions get a polite "outside what I know". Neither path calls the model.

## 6. Evaluation design

`eval/questions.jsonl` holds hand-written questions with expected behavior and gold sources:

| Type | What counts as correct |
|---|---|
| recommend | gold = every product that meets the question's hard constraints **and** is relevant to its concern (Sephora tags it for the concern or it contains a well-known active for it). This is a relevance proxy, not a judgment of which product is best. |
| product / compare | the named product(s), with minis and duplicate listings accepted as alternates |
| reviews | review snippets of the named product that mention the asked aspect (by a regex such as `white cast`), or are 1 to 2 stars for "complaints", or come from the asked skin type |
| ingredient | the CosIng entry for the ingredient |
| medical / out of scope / unanswerable | the right refusal status, or the "not sold in this catalog" note |

**Dev and test split.** I wrote the 133 dev questions after building the parser, then used them for error
analysis and fixes. To get an honest number I then wrote 40 fresh test questions (new products, new ingredients,
new phrasings) and froze them before looking at any result; they were never used to tune anything. Later, after adding the 2025 data, I wrote 4 more dev questions about it (recent
reviews of two catalog products, and reviews and the price of a 2025-only product), for 137 dev questions. A few dev
questions resemble the probe queries I used while building the parser, which is one more reason the test split is
the number to trust.

**Hand grading.** The automatic checker is itself a model, so I graded every sentence of 30 randomly sampled
answers by hand against their sources, before and after the exact checks in section 4 were added and again on
the final build with the 2025 data, plus 21
sentences the checker removed (labels in `eval/hand_grades.jsonl`, results in [EVALUATION.md](EVALUATION.md#4-grading-the-checker-by-hand)).
