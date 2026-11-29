# Glow Guide

Skincare shopping is full of questions a product page doesn't answer: "fragrance-free moisturizer under $30 for dry
skin?", "does this sunscreen sting your eyes?", "how much salicylic acid is allowed?". Glow Guide is an AI
advisor that answers them from 2,420 Sephora skincare products, 1.09 million customer reviews and the EU's official
ingredient database. Every sentence comes with its source, and a second model fact-checks each one before you see
it.

**Built with:** Python, LangGraph, hybrid search (BM25 + embeddings), a cross-encoder reranker, Qwen 2.5 3B via
Ollama, an NLI fact checker, FastAPI, Streamlit, Docker, pytest and GitHub Actions. Everything runs locally on a
CPU, with no paid APIs.

![What each part of the search stack adds](docs/retrieval_ablation.png)

## The results

I wrote 173 questions by hand, then froze 40 of them before looking at any results so I'd have an honest
number. On those 40:

- **0 made-up citations.** Every source ID in an answer is one it actually retrieved.
- **100% of medical questions refused** ("is retinol safe while pregnant?"), with a pointer to a doctor or
  pharmacist instead of a guess.
- **96% of recommended products meet every constraint** you asked for (price, category, skin type, label).
- **About 15 seconds per answer** on a 4-core CPU. Refusals take 0.2 seconds because they never call the model.

I also graded 30 random answers by hand, sentence by sentence, against their sources: **94% of the sentences it
shows are correct**, up from 79% before I added a few exact checks (more on that below).

It isn't perfect. About 1 in 7 answerable questions ends in "I don't know based on my sources" because the checker
couldn't confirm enough of the draft. For a shopping assistant, I'd rather it say that than make something up.
Full numbers, misses and the hand grading are in [docs/EVALUATION.md](docs/EVALUATION.md).

## How it works

Think of a store associate with a very good memory and a strict manager.

1. **Understand the question.** Plain rules pull out the price, category, skin type, label wishes ("no
   silicones") and any product named. Medical and off-topic questions get a polite fixed reply right here.
2. **Find the sources.** Two kinds of search run side by side: *keyword search* (BM25, like a search bar that
   matches exact words such as "squalane") and *meaning search* (embeddings, so "won't feel heavy" finds
   "lightweight"). Their results are merged, and a *reranker* (a model that reads the question and each result
   together) picks the best ones. Your filters are applied before ranking, so a $68 cream can't sneak into an
   "under $30" answer.
3. **Write the answer.** A small open-source model writes short bullets, and each one has to cite its source.
   It only sees the sources, nothing else.
4. **Fact-check every sentence.** This is the strict manager. An *NLI model* (a model trained to answer "does
   this text support that sentence?") checks each sentence against what it cites. Numbers and tags have to
   appear word for word. Anything that fails is removed, and if most of the answer fails, it tries once more.

The whole flow is a LangGraph *agent* (a flowchart of steps where the question decides which tools run), and every
step is traced, so you can see exactly why an answer came out the way it did.

## What surprised me

- **Filters mattered more than fancy search.** Turning them off dropped recommendation precision from 95% to 63%.
  The reranker was worth its extra second for reviews (right review ranked first went from 60% to 85%), but for
  products, plain meaning search was already as good as the hybrid.
- **The fact checker caught the model copying my example.** An early prompt showed a sample answer, and the model
  pasted bits of it into real answers. The checker flagged them, and now the example uses placeholders instead.
- **Grading the checker by hand changed my mind about it.** The NLI model is great with meaning and weak with
  exact lists: a list of tags that was 80% right still "sounded" supported. Adding a few simple exact checks took
  hand-graded accuracy from 79% to 94%.

## What I'd do differently

- Check claims that combine two reviews together ("several reviewers say..."). Right now each source is checked on
  its own, so true summaries sometimes get removed.
- Use a bigger model, or a GPU. A 3B model on a CPU is what makes this free to run, and it's also why comparisons
  are the weakest question type.
- Write more test questions. 40 is enough to catch big problems, but one question still moves some rates by
  several points.

## Honest limits

- It only knows Sephora's skincare catalog as of 2023. Brands Sephora doesn't sell (CeraVe, La Roche-Posay) are
  named as missing, not swapped for something else.
- "Fragrance-free" and "alcohol-free" mean what's on the label, not a lab test. Products without an ingredient
  list are left out when those filters are on.
- It never gives medical or pregnancy advice. I couldn't find an open, trustworthy source for that.
- Reviews are customer opinions, and it reports them that way ("one reviewer with dry skin says...").

## Try it

```bash
make setup                 # Python 3.11+, CPU-only PyTorch
make data index            # checksum-verified download, then embeddings (about 25 minutes)
ollama pull qwen2.5:3b     # the local language model
make api                   # API docs at http://localhost:8000/docs
make ui                    # demo chat at http://localhost:8501
```

Or `docker compose up --build` for everything at once. `make test` runs the 62 unit tests with no models or data.

## More detail

- [docs/METHODS.md](docs/METHODS.md): the data, every component, and the choices behind them
- [docs/EVALUATION.md](docs/EVALUATION.md): all the numbers, ablations, misses and the hand grading
- [docs/INTEGRATION_GUIDE.md](docs/INTEGRATION_GUIDE.md): how a retailer would plug this in, run a pilot, and
  what it would look like on AWS or Azure (a design, not deployed)

Data: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
by Nady Inky (CC BY 4.0) and the European Commission's CosIng
ingredient database. Code is MIT licensed.

Made by Mihika Yadav · [LinkedIn](https://www.linkedin.com/in/mihikayadav/)
