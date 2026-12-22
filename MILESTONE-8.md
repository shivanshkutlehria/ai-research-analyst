# Milestone 8 • Adaptive retrieval

**AI Research Analyst | Architecture proposal | Planned**

Send the model only the passages needed for the question. A single sentence may answer a sample-size question. Explaining a method may require several paragraphs. The number of passages should follow the evidence.

## Where Milestone 7.5 stops

The Overview preset supplements vector search with heading and phrase matches, up to eight passages per paper. It scans stored text at request time. Custom questions still use the existing search path. Milestone 8 would share one retrieval policy across analysis and comparison.

## Proposed architecture

**At upload** — PDF → PyMuPDF → section detection → page-aware chunks → Gemini embeddings → ChromaDB.

Detect numbered headings and typography. Map “Experimental Setup” and “Materials and Methods” to Methods. Split at section boundaries and carry section labels across pages. Preserve the original heading, page, paper ID, section ID, chunk order and index version. Mark uncertain sections as unknown.

**At question time** — FastAPI authorization → LangGraph intent routing → scoped ChromaDB search → reranking → evidence selection → Groq answer → citation checks.

Verify ownership first. Split multi-topic questions into separate searches per paper and topic. Reuse each topic embedding across authorized papers. Prefer section matches, then rank candidates by semantic similarity and heading relevance. Remove overlapping text while retaining citation locations.

## When to stop

Start with the strongest evidence. Add a passage only if it covers an unanswered part or supplies missing context. Expand to a neighboring passage when a sentence or procedure is incomplete. Stop at sufficient coverage or the token limit. Calibrate relevance thresholds on labeled questions. A similarity score alone cannot prove an answer is complete.

## How selection would work

**Abstract** — Retrieve the complete abstract in reading order, even across chunk boundaries. Exclude author details and the introduction. If the abstract cannot be identified, say so.

**Methods** — Collect design, participants and procedure for a broad question. For “How many students were interviewed?” a passage on page 1 of sample.pdf giving 20 students can be enough. Search beyond Methods if needed.

**Comparison** — For two papers and four topics, run eight scoped searches. Reserve space for each paper and topic. In the IEEE example, include the page 6 warning that the values are illustrative. Never present them as measured results.

## Failure handling and rollout

If section labels are missing or evidence is weak, widen the search once within the same authorized paper. Keep page and exact-quote checks. If evidence still fails, identify the unsupported topic and avoid drawing a conclusion from it.

Keep legacy indexes searchable. Backfill labels from stored text where reliable. Reprocess original PDFs only when boundaries or missing layout require it. Reuse embeddings for unchanged text. Build a versioned replacement before switching, retaining the old index for rollback.

## How we will evaluate it

Record expected excerpts for both example PDFs and additional papers with unusual headings. Include absent answers and unauthorized papers. Compare against 7.5 on identical questions. Measure evidence recall, relevant passages as a fraction of selected passages, citation accuracy, input tokens and p95 latency.

Start with deterministic rules and existing services. Add a learned reranker only if measured gains justify the cost. Release when irrelevant context decreases without losing evidence or citation accuracy. Require zero cross-user disclosures in isolation tests.
