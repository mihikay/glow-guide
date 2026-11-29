# Glow Guide

A skincare chatbot that answers shopping questions from real Sephora reviews and ingredient data, shows where
every sentence came from, and fact-checks itself before answering.

Ask it "fragrance-free moisturizer under $30 for dry skin?" or "do people say the Shiseido sunscreen stings their
eyes?" and it looks up the answer in 3,328 Sephora skincare products, 1.1 million customer reviews from 2008 to
2025 and the EU's official ingredient database. Then it writes a short answer with a source on each line.

**Built with:** Python, LangGraph, Ollama (Qwen 2.5 3B), sentence-transformers, FastAPI, Streamlit and Docker. It
all runs on a regular 4-core CPU, with no paid AI services.

## The results

I wrote 177 questions to test it, and set 40 of them aside before looking at any results, so I'd have a fair
score at the end. On those 40, it never cited a source it hadn't actually found, it turned down every medical
question, and 95% of the products it recommended matched everything the question asked for. An answer takes
about 23 seconds.

The part I'm proudest of is checking the checker. A second AI model reviews every sentence, but that model can be
wrong too. So I read 30 answers line by line next to their sources. At first, 79% of the sentences were right. The
mistakes followed a pattern: the checker was good at meaning but let slightly wrong lists through, like a moisturizer
described with a tag Sephora never gave it. I added a few exact checks for those cases and ran everything again.
That brought it to 94%. Then I added the 2025 reviews, ran every test again and graded the same 30 questions
once more: 87% of the sentences were right (45 of 52). Most of the misses are review summaries that stretch
what one reviewer said, and comparisons that cite only one of the two products.

That stricter checking has a cost. About 1 in 7 questions it could have answered now gets "I don't know based on
my sources." For something people use to spend money on their skin, I'd rather it say that than guess.

![What each part of the search adds](docs/retrieval_ablation.png)

## How it works

This kind of chatbot is called **RAG** (retrieval-augmented generation): instead of answering from memory, it looks
things up first, like an open-book exam.

1. **Read the question.** Simple rules pick out the price, product type, skin type and anything you want left out
   ("no fragrance"). Medical questions, like "is retinol safe while pregnant?", get a kind reply pointing to a
   doctor or pharmacist, because I couldn't find a trustworthy open source for that.
2. **Look it up.** Two searches run together. One matches exact words, like a search bar. The other matches
   meaning, so "won't feel heavy" also finds "lightweight". A third model then rereads the top results and puts the
   best ones first. Price and skin type are strict filters, so a $68 cream never shows up in an "under $30" answer.
3. **Write the answer.** A small open-source AI model writes a few bullets, and each one has to name its source.
4. **Check every sentence.** A model trained to answer "does this text support that sentence?" checks each line
   against its source. Prices, ratings and tags have to match exactly. Anything that fails gets removed.

## What surprised me

The filters did more than any of the clever search methods. Turning them off dropped the share of good
recommendations from 90% to 52%. The extra "reread the results" model mattered most for reviews, where it found
the right review first 78% of the time instead of 56%.

Matching the 2025 data to the 2023 catalog was harder than I expected. The same product often comes back with a
slightly different name ("Refillable", "PA+++"), but a loose match also joined different products, like La Mer's
Fresh and Soft creams. So I wrote a short list of words a name may gain or lose and checked every fuzzy match by
hand.

The checker also caught the AI copying my instructions. An early version of the prompt included a sample answer,
and the model kept pasting pieces of it into real answers. The checker flagged those sentences, which is how I noticed.

## Limits

It knows Sephora's skincare catalog as of 2023, plus newer reviews, prices and products through October 2025.
Ask for "recent reviews" and it only uses ones from 2024 and 2025. The 908 products that only appear in the 2025
data have no ingredient list, so it can't answer ingredient questions about them. Brands Sephora doesn't carry,
like CeraVe, aren't covered.
"Fragrance-free" means nothing fragrance-related is on the ingredient label, not that a lab tested it. And reviews
are opinions, so it always says who said what ("one reviewer with dry skin says...").

## More detail

- [How it was built](docs/METHODS.md): the data, each step, and why I chose it
- [Full evaluation](docs/EVALUATION.md): every score, what it gets wrong, and the hand grading
- [Integration guide](docs/INTEGRATION_GUIDE.md): how a store would add it to their website, including how it
  could run on AWS or Azure (a design, not deployed)

To run it yourself: `make setup data index`, `ollama pull qwen2.5:3b`, then `make api` and `make ui`.

Data: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
by Nady Inky (CC BY 4.0), Sephora Skincare Reviews & Sentiment by Natasha Messier (MIT) and the European
Commission's CosIng ingredient database. Code is MIT licensed.

Made by Mihika Yadav · [LinkedIn](https://www.linkedin.com/in/mihikayadav/)
