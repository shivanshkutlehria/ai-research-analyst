# Milestone 8.3 — Overview retrieval

The four-paper comparison improved from **8 to 14 of 16** fixed evidence targets on the section-aware index. This is retrieval coverage for one preset and four PDFs. A correct answer can cite a different passage, and finding a phrase does not prove the answer is faithful.

## What changed

- For Overview only, the selector adds per-paper BM25 lexical scores and evidence cues to semantic rank and section signals. Each topic has its own term set. BM25 rewards terms that distinguish a passage within its paper and discounts repetition. Its strongest contribution is capped at three points. The end result combines multiple changes, so the experiment cannot attribute all gains to BM25 alone.
- Abstract and opening-page statements of purpose or results gain weight. First-person caveats compete even without a formal limitations heading. These are English heuristics that can still overvalue background material.
- The RAG paper's bibliography label extended through its appendix, hiding the page 18 FEVER caveat. The selector now recognizes explicit appendix openings in that region without rewriting stored vectors. It retrieved page 18 in the new comparison.
- The eight-passage budget, ownership checks and synthesis logic remain unchanged. No new model is required by the app. The optional cross-encoder experiment adds its raw relevance scores to the top four candidates per topic. It stays outside the production path.

## Matched evaluation

We used the same four PDF hashes, topic queries and original labels as [8.2](MILESTONE-8.2.md). We reran both selectors on the same Chroma collections and shared MiniLM vectors. The 8.2 control reproduced the original hit counts. The earlier broad search is a separate baseline. See [all page ranks and timings](evaluation/hybrid_results.json).

| PDF pair | Index | 8.2 | Hybrid | Hybrid with cross-encoder |
|---|---|---:|---:|---:|
| Sample and IEEE | Section | 8/8 | 8/8 | 7/8 |
| RAG and prompt tuning | Section | 0/8 | 6/8 | 5/8 |
| Sample and IEEE | Legacy | 8/8 | 8/8 | 8/8 |
| RAG and prompt tuning | Legacy | 0/8 | 5/8 | 4/8 |
| LoRA and DPR, separate check | Section | 1/8 | 4/8 | 4/8 |
| LoRA and DPR, separate check | Legacy | 1/8 | 4/8 | 4/8 |

On the four section-indexed PDFs, strict passage-topic precision rose from 8/31 (25.8%) to 14/32 (43.8%). Mean reciprocal rank rose from 0.469 to 0.781. With the alternative evidence phrases in evaluation/alternatives.json, target coverage went from 10/16 to 14/16. These alternatives represent valid evidence for a broad topic and may describe different facts. They were not used to score the original 16 targets. The additional pair uses only strict labels.

The two remaining strict misses both concern methodology. The RAG paper's BART-large description is on page 3, while both selected methods chunks came from page 4. The prompt-tuning paper's 100-token configuration was on the selected page 4 but outside the two selected chunks. A page match alone would hide the latter miss. For the next iteration, evaluate explicit method questions and separate model architecture from experimental configuration. Keep a fresh test set before adjusting weights further.

## Performance

Median and p95 selection times in milliseconds for the section index follow. The 20 repetitions per selector include Chroma lookups, catalog processing, warnings and ranking. They exclude embedding, ingestion, model generation and web requests. The 8.2 report included query embedding, so compare the columns below directly instead of subtracting times from the old report.

| Pair | 8.2 median / p95 | Hybrid median / p95 | Cross-encoder single run |
|---|---:|---:|---:|
| Sample and IEEE | 93 / 172 | 280 / 504 | 2917 |
| RAG and prompt tuning | 154 / 397 | 137 / 385 | 3050 |
| LoRA and DPR | 190 / 353 | 180 / 292 | 5521 |

Some CPU tests ran concurrently. Only one run per pair and index used the cross-encoder, so its timing is indicative. Hybrid was slower on the original section-indexed pair. There is no consistent speed gain. The cross-encoder yielded lower coverage on the four papers and much longer waits. Leave it disabled by default.

## Reproduce

Use the same project environment and PDF paths described in the 8.2 guide. The optional additional papers are [LoRA](https://arxiv.org/abs/2106.09685) and [DPR](https://arxiv.org/abs/2004.04906). File hashes and labels are in evaluation/holdout.json.

```sh
python -m unittest discover -s tests
python -m evaluation.compare_retrieval sample.pdf IEEE_conference_paper.pdf
python -m evaluation.hybrid sample.pdf IEEE_conference_paper.pdf data/eval/rag.pdf data/eval/prompt.pdf --repeats 20
```

Append the LoRA and DPR paths in that order for the extra pair. For the optional CPU reranker, supply --cross with a local directory containing tokenizer.json and model_quint8_avx2.onnx from the onnx folder of cross-encoder/ms-marco-MiniLM-L-6-v2 (tokenizer at repository root), revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. This run reused precomputed MiniLM outputs to avoid repeating identical embeddings. The CLI computes them directly.

The --gemini option sends PDF chunks and queries to Google using local credentials. No live Gemini or Groq run was performed here. The original replay used simulated drafts and passed both paper orders and index versions. Use the 8.2 live review workflow separately for generated claims. Its retrieval control is pinned to the 8.2 selector, while its generation uses the current application.
