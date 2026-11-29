# Glow Guide

A skincare chatbot that answers shopping questions from real Sephora reviews and ingredient data, shows where
every sentence came from, and fact-checks itself before answering.

Ask it "fragrance-free moisturizer under $30 for dry skin?" or "do people say the Shiseido sunscreen stings their
eyes?" and it looks up the answer in 2,420 Sephora skincare products, 1.09 million customer reviews and the EU's
official ingredient database. Then it writes a short answer with a source on each line.

**Built with:** Python, LangGraph, Ollama (Qwen 2.5 3B), sentence-transformers, FastAPI, Streamlit and Docker. It
all runs on a regular 4-core CPU, with no paid AI services.

## The results

I wrote 173 questions to test it, and set 40 of them aside before looking at any results, so I'd have a fair
score at the end. On those 40, it never cited a source it hadn't actually found, it turned down every medical
question, and 96% of the products it recommended matched everything the question asked for. An answer takes
about 15 seconds.

The part I'm proudest of is checking the checker. A second AI model reviews every sentence, but that model can be
wrong too. So I read 30 answers line by line next to their sources. At first, 79% of the sentences were right. The
mistakes followed a pattern: the checker was good at meaning but let slightly wrong lists through, like a moisturizer
described with a tag Sephora never gave it. I added a few exact checks for those cases and ran everything again.
Now 94% of the sentences are right.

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
recommendations from 95% to 63%. The extra "reread the results" model mattered most for reviews, where it found
the right review first 85% of the time instead of 60%.

The checker also caught the AI copying my instructions. An early version of the prompt included a sample answer,
and the model kept pasting pieces of it into real answers. The checker flagged those sentences, which is how I noticed.

## What I'd do differently

I'd teach the checker to read two reviews together. Right now it checks one source at a time, so a true summary
like "several reviewers say it stings" sometimes gets removed. I'd also write more test questions, since 40 is
enough to catch big problems but small enough that one question moves some scores a lot.

## Limits

It only knows Sephora's skincare catalog as of 2023, so brands Sephora doesn't carry, like CeraVe, aren't covered.
"Fragrance-free" means nothing fragrance-related is on the ingredient label, not that a lab tested it. And reviews
are opinions, so it always says who said what ("one reviewer with dry skin says...").

## More detail

- [How it was built](docs/METHODS.md): the data, each step, and why I chose it
- [Full evaluation](docs/EVALUATION.md): every score, what it gets wrong, and the hand grading
- [Integration guide](docs/INTEGRATION_GUIDE.md): how a store would add it to their website, including how it
  could run on AWS or Azure (a design, not deployed)

To run it yourself: `make setup data index`, `ollama pull qwen2.5:3b`, then `make api` and `make ui`.

Data: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
by Nady Inky (CC BY 4.0) and the European Commission's CosIng ingredient database. Code is MIT licensed.

Made by Mihika Yadav · [LinkedIn](https://www.linkedin.com/in/mihikayadav/)
