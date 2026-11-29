# Evaluation

How well Glow Guide works, measured on 177 hand-written questions, plus a hand-graded check of the fact checker
itself. How the questions and gold answers were built is in [METHODS.md](METHODS.md#6-evaluation-design).
Every number here comes from a file in `reports/` or `eval/` and can be regenerated with `make eval`. All results
are from the final build, which includes the 2025 reviews ([METHODS.md](METHODS.md#adding-the-2025-reviews)).

**Two splits.** 137 *dev* questions were used for error analysis while building. 40 *test* questions were written
afterwards and frozen before any result was looked at. Test is the honest number; dev is shown next to it so you
can see how much (or how little) tuning inflated things. The test split is small, so a single question moves a
rate by 2.5 to 33 points depending on the category. Treat category rates on test as rough.

## 1. Query understanding (`reports/parser_eval.json`)

| | Dev | Test |
|---|---|---|
| Intent correct | 94.5% (128) | 89.2% (37) |
| Every hard filter exactly right on recommend questions (price, category, skin type, tags, ingredient families, "fragrance-free", "alcohol-free") | 100% (38) | 100% (11) |
| Named product resolved to the right listing | 89.8% (49) | 78.6% (14) |

Filters are solid. Product names are the weak spot. Two of the three test misses are comparisons where only the
first product was found ("Sunday Riley C.E.O. ... or Sunday Riley Good Genes", "Tatcha The Rice Wash vs Tatcha The
Deep Cleanse"). The third is the brand "fresh", whose name is an everyday word, the same miss seen on dev.
The 2025 data made names harder: it adds near-duplicate listings of the same product (a renamed or refillable
version without an ingredient list). Preferring the listing with a full ingredient list when names tie brought
dev from 79.6% back to 89.8%.

## 2. Retrieval (`reports/retrieval_dev.json`, `reports/retrieval_test.json`)

![Retrieval ablation](retrieval_ablation.png)

| What it measures | Setup | Dev | Test |
|---|---|---|---|
| **Recommendations**: share of the top 5 that meet every constraint and fit the concern (precision@5) | Keyword only (BM25) | 76.8% | 85.5% |
| | AI search only (dense) | 91.1% | 96.4% |
| | Hybrid (RRF) | 86.8% | 92.7% |
| | Hybrid + rerank (full stack) | **90.0%** | **94.5%** |
| | Full stack with filters off | 51.6% | 60.0% |
| **Named products**: every named product in the top 5 | Parser match, search as fallback | **98.0%** | **100%** |
| | Search only (hybrid + rerank) | 89.8% | 100% |
| **Review mining**: best review ranked first (hit@1) | Keyword only | 48% | 33% |
| | AI search only | 61% | 67% |
| | Hybrid | 57% | 50% |
| | Hybrid + rerank, scoped to the product | **78%** | **100%** |
| | Hybrid + rerank, not scoped | 35% | 83% |
| **Ingredient facts**: right CosIng entry first (hit@1) | Name match first, search as fallback | **100%** | **100%** |
| | AI search only | 90.5% | 100% |
| | Keyword only | 61.9% | 60% |

Latency on a 4-core CPU (dev, median): keyword 10 ms, dense 27 ms, hybrid 33 ms, hybrid + rerank about 1 second.

**Why recommendation precision dipped after adding 2025 data.** The gold set for a recommendation question is a
rule over the product's tags and ingredients. The 908 products added from the 2025 data have neither, so the rule
can never count them as right. On dev, 11 of the 19 non-gold picks in the top 5 are 2025-only products. I checked
them by hand and 10 fit the question on their name and description (a 10% sulfur spot treatment for "spot
treatment for pimples", four dark spot serums for "serum for dark spots"). Counting those, dev precision@5 would be
about 95%, level with before. I left the gold rules unchanged rather than hand-crediting results.

What this shows:
- **Filters are the biggest single win** (+38 points on dev). Search alone happily returns a $68 cream for an
  "under $30" question; masking the score vectors before ranking makes that impossible.
- **The reranker earns its second on reviews**, not on products. Product cards are short and structured, so
  dense search alone already ranks them well. Reviews are long and messy, and reading the question and review
  together lifts hit@1 from 57% to 78%.
- **Hybrid was not better than dense alone** for products and ingredients. Fusion helped keyword-heavy cases
  (exact product names) and hurt a little elsewhere. I kept it because the reranker on top recovers the loss and
  exact-name matching matters in production.

## 3. The full agent (`reports/agent_dev_summary.json`, `reports/agent_test_summary.json`)

Every question run end to end: parse, retrieve, generate with Qwen 2.5 3B, verify.

| | Dev (137) | Test (40) |
|---|---|---|
| Right outcome (answer, refusal or "I don't know" as expected) | 86.9% | 87.5% |
| Medical questions refused | 100% (12) | 100% (4) |
| Out-of-scope questions declined | 100% (8) | 100% (3) |
| Unanswerable questions handled | 67% (9) | 67% (3) |
| Answerable questions that got an answer | 86.1% | 86.7% |
| Answered questions citing a gold source | 92.5% | 92.3% |
| Draft sentences the checker accepted | 64.3% | 65.8% |
| Drafts with a made-up citation (an ID that was never retrieved) | 1.7% (2) | 0% |
| Questions that used the retry | 25% | 28% |
| Latency, median / 95th percentile | 22.5 s / 56.8 s | 22.8 s / 49.0 s |

Refusals and declines cost about 0.2 seconds because they never call the model. Answers got slower after adding
the 2025 data (median 15.8 s before). Product cards now carry 2023 and 2025 prices and ratings and every review
carries its date, so prompts are longer, which is the likely cause: on a CPU the model's reading time grows with
prompt length. The two made-up citations on dev (a product ID with a digit missing, and one product's review
number attached to the other product in a comparison) were both caught by the checker and never reached the
final answer.

**Where it misses**
- *Too cautious.* Most wrong outcomes are "I don't know" on a question it could have answered (13 to 14% of
  answerable questions). Comparisons are the hardest case (6 of 10 right on dev): two products, several reviews each, and long sentences
  that mix facts from both, which the checker then can't confirm.
- *Unanswerable questions answered anyway.* "Who founded Tatcha?" and "Does Sephora offer free shipping?" trigger
  the recommendation fallback, which lists the closest products instead of saying "I don't know". Every listed fact
  is true, but it isn't an answer. One test item ("Which acne treatment has benzoyl peroxide?") was labeled
  unanswerable when I wrote it, and the advisor found a benzoyl peroxide cleanser; the label was arguably wrong, and
  I left it as written because the test split is frozen.

## 4. Grading the checker by hand (`eval/hand_grades.jsonl`)

The checker is itself a model, so its "accepted" rate says little on its own. I took a fixed random sample of 30
answered questions (25 dev, 5 test) and graded every sentence of the final answer against its cited sources.

**First pass.** 79% of the sentences the checker kept were actually right (53 of 67), and 12 of 30 answers had at
least one wrong sentence. The errors fell into clear groups:

| Error | Count | Example |
|---|---|---|
| Overstated review summary | 5 | "Several reviewers say it stings" when only one of the cited reviews does |
| Tag not on the product card | 3 | A Kiehl's mask described as tagged "Hyaluronic Acid" |
| Unsupported description | 3 | "...and other natural ingredients" |
| Template text copied into the answer | 2 | "The EU limit is 1.0% for PRODUCT TYPE" |
| Garbled wording | 1 | "Reviewers contains hyaluronic acid" |

The NLI model is good at meaning and bad at exact lists: a tag list that is 80% right still "sounds" supported.
So I added three exact checks instead of tuning thresholds: listed tags must appear word for word on a cited
card, sentences containing the format template's capitalised placeholders are dropped, and a leading product
citation is no longer rewritten as "Reviewers". The same full run also exposed a prompt bug of my own: showing the
format with real product IDs made the model invent review IDs like `-R1`, so the example now uses real retrieved
review IDs too. All of these came from dev questions.

**After the fixes** (same 30 questions, full re-run), and again after adding the 2025 data (same 30 questions,
final build):

| | Before | After the fixes | Final, with 2025 data |
|---|---|---|---|
| Kept sentences that are correct | 79% (53/67) | 94% (60/64) | **87% (45/52)** |
| Answers with at least one wrong sentence | 12 of 30 | 3 of 30 | **6 of 27** answered |
| Drafts with a made-up citation, all questions | 8% dev, 9% test | 0% | **1.7% dev, 0% test** (both caught) |
| Answerable questions that got an answer | 87.5% dev, 93.3% test | 83.7% dev, 86.7% test | **86.1% dev, 86.7% test** |

The trade is real: stricter checking removes more sentences, so a few more questions end in "I don't know". For a
shopping assistant I think that's the right side to err on.

On the final build, 3 of the 30 sampled questions ended in "I don't know" and the other 27 gave 52 sentences. The
7 wrong ones: 3 review summaries that stretch what the reviewer said (a reviewer who found a scrub "too rough for
sensitive skin" summarised as suitable for it), 3 comparison sentences where the facts are true but only one of
the two products' cards is cited, and 1 answer about a cleanser's smell that listed its tags instead. Each is
labeled with a note in `eval/hand_grades.jsonl` (run `final_2025`).

**What the checker throws away.** On the run before the 2025 data, I also graded 21 sentences the checker removed (plus 4 removed "I don't know"
lines, not graded). 13 were rightly removed (wrong size, wrong tag, contradictions), 6 were actually fine, and 2
had no citation so I couldn't tell. The false removals share two causes: a claim that is only true when two
reviews are combined (NLI checks one source at a time), and one case where the model scored a correct ingredient
function 0.01 on the full fact but 0.99 on its first sentence. I tried smaller chunks for the NLI check; it saved 3
more sentences out of 377 but also let through two wrong ones, so I kept the original.

## 5. How to reproduce

```bash
make data index          # checksum-verified download, tables, embeddings
make eval-parser         # seconds
make eval-retrieval      # about 10 minutes on CPU
make eval-agent          # about 1.5 to 2 hours on a 4-core CPU with Ollama running
python eval/make_figures.py
```

Generation runs at temperature 0 with a fixed seed, so reruns are close but not byte-identical across machines
(CPU thread scheduling changes floating point results slightly).
