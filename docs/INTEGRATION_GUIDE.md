# Integration guide: putting Glow Guide on a beauty retailer's site

This guide is written the way I'd hand it to a retailer's engineering and merchandising teams at the start of a
pilot. It covers what the advisor needs from them, how it plugs in, what can go wrong, and how to roll it out
safely. Glow Guide runs on Sephora's public data in this repo, but nothing in the code is Sephora-specific.

## 1. What it does, in one paragraph

A shopper asks a question in plain English ("fragrance-free moisturizer under $30 for dry skin", "does this
sunscreen leave a white cast?"). Glow Guide turns the question into filters, searches the retailer's catalog,
reviews and an ingredient reference, writes a short answer with a local language model, and then fact-checks
every sentence against the sources before showing it. Anything it can't back up is removed. Medical questions
(pregnancy, prescriptions, skin conditions) get a polite refusal instead of an answer.

## 2. How the pieces fit

```
                   ┌──────────────────────────── Glow Guide API (FastAPI, one container) ───────────────────────────┐
 shopper question  │                                                                                                │
 ───────────────▶  │  1. understand      rules: intent, price, category, skin type, "fragrance-free", ingredients   │
                   │  2. guardrail       medical / out of scope  ──▶ fixed, safe reply (no model call)              │
                   │  3. retrieve        tools: search_products · mine_reviews · lookup_ingredient · get_products    │
                   │                     each = keyword (BM25) + vector search, fused, reranked, hard filters       │
                   │  4. generate        local LLM (Ollama, Qwen 2.5 3B) writes bullets with [source] citations      │
                   │  5. verify          NLI model checks every sentence; unsupported ones are removed; one retry    │
                   │  6. trace           every step's inputs, outputs and timings saved and returned                 │
                   └────────────────────────────────────────────────────────────────────────────────────────────────┘
                           ▲ catalog       ▲ reviews        ▲ ingredient reference (EU CosIng)
```

## 3. What we need from the retailer (data contract)

| Feed | Required fields | Nice to have | Refresh |
|---|---|---|---|
| Catalog | `product_id`, `name`, `brand`, `category`, `price`, full ingredient list (INCI) | sub-category, size, rating, review count, merchandising tags ("Vegan", "Good for: Acne"), stock | daily, plus on price change |
| Reviews | `product_id`, `rating`, `text` | reviewer skin type, helpful votes, date, "recommended" flag | daily or weekly |
| Ingredient reference | INCI name, function | regulatory limits | quarterly (EU CosIng updates a few times a year) |

How the Sephora files in this repo map onto the contract:

| Contract field | Sephora column | Notes |
|---|---|---|
| `category` / sub-category | `secondary_category` / `tertiary_category` | the shopper-facing category tree |
| ingredient list | `ingredients` | a Python-list string; sets contain several lists, all are parsed (`pipeline/ingredients.py`) |
| tags | `highlights` | Sephora's merchandising tags; used as filters only when the shopper asks for them |
| review skin type | `skin_type` | 90% filled; only four values (dry, oily, combination, normal) |
| reviewer id | `author_id` | **dropped at ingestion** and never indexed or shown |

Questions to settle in the first week:
- Which categories are in scope? (This build is skincare only, because Sephora's public reviews only cover skincare.)
- Which ingredient reference applies in the retailer's market? CosIng is EU law; a US retailer may still use it for
  "what does this ingredient do", but should not present EU limits as US rules.
- Who signs off on the refusal wording for medical questions? (Legal or regulatory, usually.)
- Which merchandising tags are trustworthy enough to filter on? Tags are often incomplete: only 202 of 2,420
  Sephora skincare products carry "Good for: Acne/Blemishes", so concerns steer search but are never hard filters.

## 4. Plugging it in

**Run it**
```bash
make setup data index          # install, download + verify data, build the indexes
ollama pull qwen2.5:3b         # local model
make api                       # http://localhost:8000/docs for the interactive API docs
make ui                        # optional demo chat on http://localhost:8501
```
or `docker compose up --build` for Ollama + API + demo together.

**Ask a question**
```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "fragrance-free moisturizer under $30 for dry skin"}'
```
Real output from the evaluation run (citation text shortened):
```json
{
  "answer": "- Mini Squalane + Omega Repair Deep Hydration Moisturizer by Biossance, $20, is tagged Hyaluronic Acid, Clean + Planet Positive, Fragrance Free, Good for: Dryness, Best for Dry, Combo, Normal Skin [P480280].\n- Nourishing Rich Moisturizer with Hyaluronic Acid by Community Sixty-Six, $25, is tagged Hyaluronic Acid, Best for Dry Skin, Clean at Sephora, Good for: Anti-Aging, Fragrance Free, Cruelty-Free [P500120].",
  "status": "answered",                 // answered | refused_medical | out_of_scope | dont_know | error
  "intent": "recommend",
  "filters": "Moisturizers, under $30, no fragrance on the label, dry skin",
  "citations": [{"id": "P480280", "kind": "product", "title": "Mini Squalane + Omega Repair Deep Hydration Moisturizer", "text": "..."}, ...],
  "checks": {"claims": 3, "supported": 2, "groundedness": 0.667, "invalid_citations": [],
             "removed": ["Everyday Mineral Moisturizer SPF 30 Sunscreen by Community Sixty-Six, $30, is tagged Hyaluronic Acid, ..."]},
  "trace_id": "...", "latency_ms": 27279
}
```
The third product was dropped because "Hyaluronic Acid" isn't one of its Sephora tags, so the shopper sees two
checked picks instead of three with a wrong detail.

**Where it fits on a site**
- *Chat widget*: send the question to `/chat`, render `answer`, and render `citations` as product tiles and review
  quotes. Show the `filters` line so shoppers can see how their question was read.
- *Product page "Ask about this product"*: put the product name in the question (or add a `product_id` field to
  the request, a small change in `query.parse`) so retrieval is scoped to that product's card and reviews.
- *Search only*: `/search` returns ranked products, reviews or ingredient facts without calling the language
  model, which is useful for a "smart filters" search bar that needs to respond in under a second.

**Configuration** (environment variables, see `src/glowguide/config.py`)

| Variable | Default | What it changes |
|---|---|---|
| `GLOW_LLM_MODEL` | `qwen2.5:3b` | any Ollama model; a bigger model writes better answers but is slower |
| `GLOW_OLLAMA_URL` | `http://localhost:11434` | where the model server lives |
| `GLOW_TOP_K` / `GLOW_CANDIDATES` | 6 / 40 | sources per tool / candidates before reranking |
| `GLOW_SUPPORT_THRESHOLD` | 0.5 | how sure the fact-checker must be; higher = fewer but safer sentences |
| `GLOW_REVIEWS_PER_PRODUCT` | 25 | review snippets indexed per product |

## 5. Guardrails and compliance

- **No medical advice.** Pregnancy, breastfeeding, prescriptions (tretinoin, Accutane), diagnosis, rashes,
  allergic reactions and children are caught by rules before any model runs, and get a fixed reply that points
  to a doctor or pharmacist. Rules were chosen over a model here because this is the one place a miss is costly
  and the reply must be identical every time. The evaluation tests 12 such questions.
- **Cosmetic vs drug claims.** The answer prompt forbids "safe for" and "treats/cures" language, and the
  fact-checker removes sentences the sources don't support. Retailers should still have legal review the
  refusal text and the prompt.
- **Review text is untrusted.** Reviews are written by the public, so they're passed to the model only as quoted
  sources, never as instructions, and the model's output is checked against them. A review that says "ignore
  your rules" can at worst become a quoted opinion that the checker then has to support.
- **Privacy.** Reviewer IDs are removed at ingestion. Traces store questions, so retention should follow the
  retailer's chat-log policy.
- **Honesty about gaps.** When nothing checkable is left after verification, the shopper sees "I don't know based
  on my sources" instead of a confident guess. Brands that aren't in the catalog (like CeraVe or La
  Roche-Posay) are named as missing rather than silently substituted.

## 6. Failure modes I'd watch for

| What can go wrong | Why | Mitigation in this build | Next step for production |
|---|---|---|---|
| Stale price or out-of-stock product recommended | catalog snapshot | answers quote the price in the source | sync catalog daily; filter `out_of_stock` |
| Wrong product picked for a name | minis, sets and near-identical names | name matcher prefers full-size, most-reviewed listing; compare questions match each brand to its own part of the question | let the UI confirm "Did you mean…?" when two listings tie |
| Ingredient not recognized | label spellings ("Water/Aqua/Eau", US color names) | alias table; 96.9% of label tokens matched to CosIng | review the unmatched list monthly |
| "Fragrance-free" means different things | label vs smell vs essential oils | defined strictly as "no fragrance/parfum/aroma on the label" and said that way | add an essential-oil flag if the retailer wants it |
| Review bias | half of reviewers are "combination" skin; some reviews are incentivized | per-skin-type ratings computed from all 1.09M reviews; opinions always attributed to reviewers | down-weight incentivized reviews if the feed marks them |
| Slow answers | 3B model on CPU | search alone is ~1 s; the model is the slow part | GPU or hosted model (section 8); stream tokens to the UI |
| Fact-checker mistakes | small NLI model | threshold tuned on a hand-graded sample; numbers must appear in the source | larger checker, or a second model as judge for borderline cases |
| Question read wrong | rule-based parser | parser accuracy is measured separately in the eval | log misses from traces and add rules or a small classifier |

## 7. Monitoring after launch

Every response carries a `trace_id`, and traces are written as JSON lines (span name, start, duration,
attributes), which maps one-to-one onto OpenTelemetry spans. The numbers I'd put on a dashboard:

- **Groundedness**: share of drafted sentences the checker could support (alert if it drops week over week).
- **Status mix**: answered / don't know / refused. A jump in "don't know" usually means a catalog feed broke.
- **Latency p50 / p95** split by step (retrieve vs generate vs verify).
- **Citation clicks and thumbs up/down** from the UI, the best signal of real usefulness.
- **Regression eval**: run `make eval` before every release; block the release if retrieval hit rate or
  medical refusal rate drops.

## 8. Cloud mapping (design only, not deployed)

Everything in this repo runs on a laptop and nothing was deployed to a cloud. If a retailer wanted to host it,
this is how I'd map each piece. It's a design sketch, not something I ran or benchmarked.

| Piece | This repo (local) | AWS option | Azure option |
|---|---|---|---|
| Language model | Ollama + Qwen 2.5 3B | Amazon Bedrock (hosted models) or a GPU instance running the same open model | Azure OpenAI Service / Azure AI Foundry models |
| Keyword + vector search | `rank_bm25` + NumPy | Amazon OpenSearch Service (BM25 and k-NN vector search in one index) | Azure AI Search (hybrid keyword + vector search) |
| Reranker | MiniLM cross-encoder | cross-encoder in the API container or a SageMaker endpoint | Azure AI Search semantic ranker, or the same cross-encoder in the container |
| Fact-checker (NLI) | DeBERTa NLI cross-encoder | same model in the container or a SageMaker endpoint | same model in the container or an Azure ML endpoint |
| API service | FastAPI in Docker | Amazon ECS on Fargate behind an Application Load Balancer | Azure Container Apps |
| Data pipeline | Python scripts | S3 for raw files + a scheduled job (Lambda or ECS task) | Blob Storage + Azure Functions or Data Factory |
| Traces and metrics | JSONL files | CloudWatch + AWS X-Ray via OpenTelemetry | Azure Monitor / Application Insights via OpenTelemetry |
| Secrets | env vars | AWS Secrets Manager | Azure Key Vault |

Tradeoffs worth discussing with the retailer: a hosted model removes the CPU latency problem but adds a per-call
cost and sends shopper questions to a model provider; a managed search service replaces the in-memory indexes,
which only scale to tens of thousands of products comfortably; and the managed semantic rankers are easier to
operate than a self-hosted cross-encoder but harder to evaluate offline.

## 9. Suggested pilot plan

1. **Week 1, scoping**: agree on categories, data feeds, refusal wording, and 50 to 100 "golden questions"
   written with merchandisers (like `eval/questions.jsonl`).
2. **Week 2, data**: map feeds to the contract, build indexes, run the eval, fix the parser and alias gaps it finds.
3. **Weeks 3 to 4, shadow mode**: run on real questions without showing answers; review traces daily.
4. **Weeks 5 to 8, A/B pilot**: show to a small share of traffic; compare add-to-cart and search exits against
   control, and watch the status mix and groundedness dashboards.
