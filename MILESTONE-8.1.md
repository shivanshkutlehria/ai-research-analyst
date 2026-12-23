# Milestone 8.1 • Comparison evidence and answer reliability

## Why this change

In a Milestone 8 Overview run, five entries were rejected by the combined length and copying rule. Three survived. The IEEE example displayed an accuracy value without its sample-data warning. The old logs contain counts, so the exact rejected responses cannot be reconstructed.

## Pipeline

1. Adaptive retrieval still selects topic-tagged passages. The findings path also scans the authorized paper's existing catalog for explicit qualifications. Up to two relevant pages are kept outside the model's eight selectable passage IDs.
2. The model can return one to three passage IDs per source and topic. The parser still accepts the earlier single-ID format. Each ID must resolve inside the selected source, and every supporting citation must match the Overview topic. Numeric claims are checked against the combined support. This is a provenance check, not a proof that a claim follows from the text.
3. The comparison graph preserves long supported paraphrases through 700 characters. Long verbatim spans through 800 characters are disclosed as quotations. A quotation can be rewritten, but a failed rewrite leaves the original available.
4. For a partial Overview with a malformed, oversized or quoted entry, the graph can make one extra call with just the remaining slots and their candidate passages. It skips recovery after truncation, a completely unusable draft or 35 seconds of elapsed time. The repair request has a 10-second provider timeout and a 1,200-token limit. A rate limit activates the existing comparison cooldown. No successful card is overwritten.
5. Before publishing, the server checks for illustrative results. It substitutes a caution and links the original evidence and qualifications. A flagged paper cannot be ranked by the generated synthesis. Missing summaries can fall back to a labeled juxtaposition of short accepted answers. That fallback adds no inference.
6. Field diagnostics count allowlisted schema fields without logging unknown keys, user inputs or original model responses. The UI shows additional citations and qualifications separately from suggestions.

## Reproduce locally

Run these commands from the project root with the backend environment active.

    python -m unittest discover -s tests
    python -m evaluation.compare_retrieval /path/to/sample.pdf /path/to/IEEE_conference_paper.pdf
    cd frontend
    npm run lint
    npm run build
    npm test -- --workers=1

The replay uses PyMuPDF, ephemeral Chroma collections, deterministic local word vectors and simulated model drafts. It checks both paper orders, new and legacy indexes, a five-quotation scenario and a page 7 metric presented without the pages 6 and 8 warnings. The metric test isolates validation by injecting the table as the selected passage. It does not measure live provider accuracy.

## Boundaries

English warning patterns may be overcautious on papers mixing illustrative and measured experiments. They can miss unusual wording. Numeric presence does not verify units, reasoning, or causal interpretation. A selective retry adds cost and latency. Check a live Overview, a mixed-results paper, an unseen pair, and a question with genuinely absent evidence before concluding the production issue is resolved.
