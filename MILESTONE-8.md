# Milestone 8 • Adaptive retrieval

Local implementation. Production model behavior still needs verification.

## What changed

The earlier Overview used one broad vector search plus a scan for headings. A heading could precede the actual research question by a whole chunk. One combined prompt gave the generator little guidance about which evidence belonged to which topic.

1. **Ingestion** — core/sections.py removes repeated marginal lines and associated page numbers. It recognizes common English headings, including numbered sections, then carries the current section to the next page. core/ingest.py splits within those boundaries, keeping the existing 800-character target and 100-character overlap. Chroma metadata records the heading, normalized section, section ID, position and index version.
2. **Existing indexes** — the application retains the original IDs and vectors. For legacy records it uses the numeric ID suffix to recover order and identifies sections at read time. Duplicate and partially completed uploads keep the original splitter. Rebuilding is unnecessary for this release. Legacy inference cannot undo every old split.
3. **Routing** — the LangGraph retrieval node and the comparison endpoint share core/adaptive.py. Recognized questions route to abstracts, objectives, methods, findings or limitations. Unrecognized single-paper questions retain the previous semantic retriever. Comparison still checks ownership before querying.
4. **Selection** — Overview embeds four topic queries in a batch and reuses their vectors across two to four papers. Each paper gets four scoped Chroma searches. Ranking combines semantic order, section matches, question terms and textual signals. A limitations paragraph mentioning interviews is penalized for methodology. Abstract passages use section order. An incomplete focused passage can pull its neighbor from the same section.
5. **Budget** — focused searches can stop after one strong participant count. Otherwise ranking drops low-scoring candidates relative to the best hit. Overview allocates up to two per topic, taking the first choice for each before seconds. Exact duplicates on the same page share topic tags. The comparison cap is eight passages per paper, single-paper analysis typically five. These are passage caps, not a guaranteed token budget.
6. **Answers** — one Groq call drafts concise claims with passage IDs. The backend derives source from the ID, checks any explicit source, rejects verbose copied text, validates numerical support, and checks Overview topic membership. A failed supporting claim suppresses its synthesis. Existing rate limiting still applies. A partial report may offer a separately labeled suggestion to review. A suggestion is never used as a verified answer. A completely unusable Overview still reports an error.

## Reproduce the offline check

From the repository root in the project environment, run

    python -m evaluation.compare_retrieval /path/to/sample.pdf /path/to/IEEE_conference_paper.pdf
    python -m unittest discover -s tests

This uses actual PDF extraction, ephemeral Chroma collections and deterministic word vectors. A simulated model selects a predeclared marker only if present in the topic candidates. The harness verifies paper attribution and excerpt provenance in both orders, for legacy and fresh indexes. It also checks focused queries. PDF files and embeddings stay out of Git. No provider credentials are required.

## Release criteria and limitations

The marker check is a regression test on two known papers. It cannot measure independent accuracy or prove the model interprets the evidence correctly. Validate on unseen papers including scans, unusual headings and missing answers. Test the deployed providers and compare citation accuracy, relevant passage fraction, input tokens and latency. In particular, check that illustrative IEEE results remain clearly qualified and that the answer describes methodology separately from limitations.

Section routing is heuristic. It currently reads the selected paper's stored text and metadata for topic searches, adding CPU and memory cost. Four topic vectors increase embedding work relative to one broad query. If profiling justifies it, move more filtering into Chroma and evaluate a learned reranker against this baseline.

## Local results for the two uploaded PDFs

| Run | Target passages available | Passage text characters |
| --- | ---: | ---: |
| 7.7 baseline, single broad query | 8/8 | 12,042 |
| Adaptive retrieval on the legacy index | 8/8 | 8,079 |
| Adaptive retrieval on the new index | 8/8 | 10,570 |

Counts were unchanged when paper order was reversed. The adaptive runs also required the target to be tagged for its intended topic. Character totals exclude prompts and JSON. They do not measure token cost. The live 7.7 result with three accepted cards is a different metric and cannot be used as a retrieval baseline.
