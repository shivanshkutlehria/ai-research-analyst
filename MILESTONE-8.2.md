# Milestone 8.2 — Comparing retrieval on four papers

The benchmark uses the actual Overview question, PDF extractor, splitters, Chroma and adaptive selector. Its two fixed pairs are the original sample and IEEE PDFs, then [Lewis et al.](https://arxiv.org/abs/2005.11401) and [Lester et al.](https://arxiv.org/abs/2104.08691). These last two were new to the project evaluation. Each paper has one preselected evidence target for each of four topics. See evaluation/overview_cases.json for file digests, PDF pages and phrases. The program rejects different PDFs or missing source labels before embedding.

## Reproduce

Use the project's Python 3.12 environment. Substitute your paths to the original two PDFs.

```sh
mkdir -p data/eval
curl -fL https://arxiv.org/pdf/2005.11401 -o data/eval/rag.pdf
curl -fL https://arxiv.org/pdf/2104.08691 -o data/eval/prompt.pdf
python -m evaluation.overview sample.pdf IEEE_conference_paper.pdf data/eval/rag.pdf data/eval/prompt.pdf --repeats 20 > data/eval/overview.json
python -m unittest discover -s tests
```

The default uses Chroma's CPU all-MiniLM-L6-v2 ONNX encoder. The first run downloads model weights and needs a writable home cache. The model runs locally. Each split strategy gets a new, randomly named in-memory collection which is deleted on exit. No account, production library or deployment is involved.

## What to read in the JSON

- **broad** embeds the whole question once and takes eight vector hits per paper. This is a budget-matched control, not a replay of a historical release. **adaptive** embeds four topic queries and uses the current topic router, scoring and selection. Both have an eight-passage ceiling per paper.
- **hits** counts paper/topic targets where both page and normalized phrase match. Adaptive requires the topic tag too. **anywhere** ignores tags and helps locate routing losses. The broad list is offered to every topic.
- **recall** is hits divided by eight targets per pair. **precision** is matching passage-topic pairs divided by all considered passage-topic pairs. One broad passage is considered four times, once per topic. A multi-tagged adaptive passage is considered once per assigned tag. This measures concentration of labeled evidence. It is sensitive to different list sizes and incomplete labels.
- **mrr** averages the reciprocal of the first matching rank within each topic, assigning zero for a miss. Position two earns half credit. Each row lists candidate pages and first matching rank. An alternative relevant passage can score zero. The IEEE findings target deliberately checks for the warning on page 6. The RAG limitation is a particularly specific FEVER evidence extraction caveat in appendix E.
- **timing** covers query embedding and both papers' searches including selection and warning scans in adaptive mode. It excludes PDF processing, generation, network hosting and UI. Median and nearest-rank p95 summarize repeated runs. Quality uses the last selection. Repeats measure timing, not additional independent questions. **index_seconds** includes chunking, model initialization when needed, embedding and writes after PDF extraction. Characters count selected passage text only.

## Measuring actual answer quality

Only use live mode with permission to send these documents to Google and passages to Groq. Set GOOGLE_API_KEY and GROQ_API_KEY in the local environment. The live report contains paper excerpts. Keep it in ignored data storage.

```sh
python -m evaluation.overview sample.pdf IEEE_conference_paper.pdf data/eval/rag.pdf data/eval/prompt.pdf --live > data/eval/live-overview.json
python -m evaluation.overview_review data/eval/live-overview.json data/eval/review-overview.json
```

Live mode uses the new index only. It defaults to one measured retrieval per strategy and pair to limit cost. It also independently runs the full comparison graph once per pair, including its own fresh search and possible repair. Inspect generation for accepted entries, elapsed time, diagnostics and reported input/output token counts. Treat missing usage as unknown. Provider errors should be investigated separately. The graph run bypasses HTTP, authentication and browser overhead.

Review each accepted card against the PDF. Split it into atomic factual claims. Count only those entailed by its citations, including scope, units and illustrative status. A citation counts as correct only when both the source page and its support are correct. The review file binds the counts to the run digest. Faithfulness and citation precision are micro-averages over reviewed cards, excluding suggestions and joint summaries. Always report failed requests and accepted coverage alongside them. A system that abstains on every difficult case can otherwise look excellent.

## Results on the Milestone 8.1 retrieval code

[Raw benchmark output](evaluation/overview_baseline.json) includes per-topic pages and ranks. Timings reflect a shared CPU environment. The backend suite and replay overlapped part of the run. Treat timing differences as indicative only.

| Index | Pair | Search | Target hits | Target precision | MRR | Median | p95 |
|---|---|---|---:|---:|---:|---:|---:|
| Legacy | Original | Broad | 2/8 | 3.1% | .146 | 849 ms | 1565 ms |
| Legacy | Original | Adaptive | 8/8 | 57.1% | .938 | 2720 ms | 3725 ms |
| Legacy | New | Broad | 0/8 | 0% | 0 | 1142 ms | 1615 ms |
| Legacy | New | Adaptive | 0/8 | 0% | 0 | 2638 ms | 4993 ms |
| Section | Original | Broad | 1/8 | 1.6% | .031 | 1050 ms | 1515 ms |
| Section | Original | Adaptive | 8/8 | 53.3% | .938 | 2716 ms | 3446 ms |
| Section | New | Broad | 0/8 | 0% | 0 | 919 ms | 1340 ms |
| Section | New | Adaptive | 0/8 | 0% | 0 | 2596 ms | 4105 ms |

On the section index the original pair had seven first-place matches and one second-place match (sample findings on page 5). Eight of 15 assigned passage-topic pairs matched the narrow labels. The other seven may contain additional useful context.

For the new pair, all eight phrases survived both splitters, exactly once apiece. On the section index no selected chunk contained a target. On the legacy index the prompt tuning objective appeared in the pool but lacked the objectives tag. These are real selection gaps for specific passages. They do not imply zero useful evidence. For example, the RAG findings label points to a summary on page 1. The selector returned pages 8 and 6, which contain actual result tables. Page-level inspection cannot prove the selected chunks contained those tables. Conversely, neither RAG limitations candidate came from page 18, so the specific FEVER caveat was unavailable as a cited candidate.

The original pair supplied development examples, so high scores there show regression protection. The new papers show that coverage of preselected passages does not transfer reliably under this local encoder. Label alternative passages independently and add narrow questions about the exact facts before tuning the ranker. Reserve another unseen pair for confirmation. Live Gemini/Groq quality, answer faithfulness, citation precision and token use remain unmeasured in this run.
