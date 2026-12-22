# Milestone 5 · Measuring retrieval and answers

## What we measured

We used two public papers, [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7)
and [BERT](https://arxiv.org/abs/1810.04805v2). See evaluation/cases.json for
ten factual questions and two deliberately unanswerable questions. Page numbers
start at 1 in the PDF. SHA-256 checks pin the files. If the default arXiv
download changes, save the specified version under data/eval/attention.pdf
or data/eval/bert.pdf and check the digest before changing labels.

The offline experiment runs the project's PDF extraction with a local BM25
keyword ranker. BM25 rewards uncommon matching terms and adjusts for passage
length. Each question searches only the relevant paper. Production uses Gemini
and Chroma. These results describe a comparator, not the deployed assistant.

| Characters / overlap | Top k | Page hit | Evidence hit | MRR |
|---|---:|---:|---:|---:|
| 800 / 100 | 1 | 80% | 70% | .700 |
| 800 / 100 | 3 | 90% | 80% | .750 |
| 800 / 100 | 5 | 100% | 100% | .790 |
| 400 / 50 | 1 | 70% | 50% | .500 |
| 400 / 50 | 3 | 90% | 90% | .683 |
| 400 / 50 | 5 | 90% | 90% | .683 |

A page hit means any returned chunk came from a labeled page. An evidence hit
also requires an accepted answer string in that chunk. MRR averages 1/rank
of the first matching chunk, with zero on misses. A string can appear in the
wrong context. These are retrieval proxies. The two absent questions only
enter the generation review.

The smaller chunks missed B4 at five results. At three results they found
one more answer than the larger chunks. Keep the app unchanged until a larger,
held-out evaluation with real embeddings confirms a benefit. A single case
moves this score by ten percentage points. A2 originally missed a valid
alternate wording, so labels were refined after inspection.

Mean full ranking times were 0.258 ms (800) and 0.405 ms (400) on this run.
Each ranking was sliced at three cutoffs. Timings exclude preprocessing,
network, model calls and generation. Offline provider cost was zero.
Full results are in [baseline.json](evaluation/baseline.json).

## Reproduce from the repository root

Run uv sync --locked then uv run python -m evaluation.run. First use downloads
both PDFs. Later runs reuse the verified files. Output goes to data/eval/offline.json.
Run uv run python -m unittest discover -s tests for offline regression checks.

## Live measurements pending

In a private development environment configure GOOGLE_API_KEY and GROQ_API_KEY.
Run uv run python -m evaluation.run --live only when willing to use quota.
This embeds both papers afresh in temporary storage, runs the actual LangGraph
workflow with independent questions and records passages, answers, token usage
when reported, and graph time in data/eval/live.json. It bypasses web auth and
HTTP overhead. Each new run replaces the local live report. Record GROQ_MODEL,
date and provider rates alongside any published result.

Run uv run python -m evaluation.review. Compare every factual statement with
the retrieved text. For each claim and cited page, count a correct pair only
if the passage on that page supports the claim. Count a refusal without factual
claims as zero claims. Score correctness against the question and original paper
separately. For absent questions, credit clear abstention without invented facts.
A second reviewer should check disagreements before publishing.

Faithfulness divides supported claims by all claims. Citation precision divides
supported pairs by cited pairs. Coverage divides correctly cited claims by all
claims. Empty denominators yield null. Scores are pooled across answers.
Review progress is saved by run digest. The extracted page mentions are hints.

Run uv run python -m evaluation.cost --input-rate X --output-rate Y --embedding-cost Z
with X and Y in USD per million Groq tokens and Z the total Gemini USD charge
for this isolated run including indexing. Verify usage against billing first.
Unknown charges must remain unreported. No live quality or billing claims yet.
