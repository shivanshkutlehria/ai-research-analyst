# Milestone 8.4 — Recovering missing comparison answers

## Failure and change

Production logged a four-paper request with 29 retrieved chunks, zero accepted claims and invalid_envelope. The old parser discarded the whole draft before validating individual claims. Another four-paper request retained four claims. Logs did not identify the corresponding paper/topic pairs or the exact rejected JSON. The older repair condition required a partial success plus a particular validation error. A missing source could therefore pass through without recovery.

The new path in core/comparison.py and core/slots.py handles three or four sources. It uses the same scoped retrieval and authorization checks. No re-index is required.

1. The server builds one slot per requested topic and paper, for example B_methods. Each has a list of allowed passage IDs. Only recognized topic candidates are offered. General questions use one answer slot per paper.
2. LangGraph runs the extraction stage with at most two papers per call, in order. The second call keeps C and D identifiers. Groq's GPT-OSS 120B and 20B use strict JSON schemas with required keys and per-slot ID enums. Other configured models retain JSON object mode and server validation.
3. Each slot resolves independently against its own paper. A blank answer and empty ID list mean insufficient evidence. A malformed response, omitted answer, wrong reference or unsupported quantity leaves the slot open. No failed batch can replace an earlier verified claim.
4. One optional recovery call targets missing slots. An explicit abstention is retried only with a new candidate from focused reranking of the same paper using an existing topic vector. A malformed or omitted entry can reuse existing evidence. More than eight missing slots limits recovery to one passage per slot. Recovery uses fresh local IDs and validates each one before merging.
5. The server applies illustrative-results qualifications before any joint inference. When coverage is complete and budget remains, the synthesis step receives verified claims and the question, without raw PDF passages. It rejects summaries with missing source labels, new digits or page references. Rows with qualifications keep the caution. Short accepted answers can be shown side by side if synthesis fails or recovery used the last call.
6. The UI marks partial reports. Suggestions remain review material and do not count toward coverage. A rate limit stops further calls. The backend retains any accepted claims and uses the existing cooldown. Without usable output a provider failure may still return an error.

Two-paper comparisons retain the original joint draft path with schema constraints on supported models. Two-paper Overview can also repair omitted sources or an invalid envelope. The new extraction path makes at most three model calls total. Deadlines gate optional work inside the 50-second worker budget. Three calls can consume more quota than the old single draft.

## Diagnosis and reproduction

Coverage is a matrix of accepted entries by row and source order. For Overview its rows are objectives, methods, key findings and limitations. The request ID connects comparison diagnostics to the API status and latency. Counters distinguish invalid structure, omissions, explicit abstentions, new candidates, repairs and remaining gaps. They exclude raw prompts, model drafts, paper names and excerpts.

Run from the repository root using the backend environment. The four files must match the hashes in evaluation/overview_cases.json.

```sh
python -m unittest discover -s tests
python -m evaluation.compare_retrieval sample.pdf IEEE_conference_paper.pdf
python -m evaluation.four_papers sample.pdf IEEE_conference_paper.pdf rag.pdf prompt.pdf
cd frontend
npm run lint
npm run build
npm test -- --workers=1
```

The four-paper harness uses real PDF extraction, both splitters, MiniLM vectors, Chroma and both paper orders. It exercises LangChain and the Groq SDK through a local HTTP fixture. Most cases deliberately return excerpts to test source attribution, error isolation, recovery and qualification. The stricter markers case abstains unless the predefined phrase is present and checks its PDF page. It does not grade generated prose. The first local run may download MiniLM weights.

Before declaring production resolved, repeat Overview and each focused preset in the deployed app. Verify every answer against the cited PDF. Check the IEEE warning and distinguish missing evidence from missing provider responses. Match partial reports to the coverage matrix. Check actual Gemini candidate quality, Groq schema handling, tokens and rate limits independently.

## Local verification

70 backend tests and 10 browser tests passed, along with the frontend lint and build checks. The earlier two-paper replay passed, including the IEEE warning on pages 6 and 8 for the page 7 table.

All 32 offline four-paper scenarios passed. Each of two index formats and two paper orders ran five Overview cases plus one omission case each for Methods, Findings and Limitations. The run reused cached MiniLM embeddings. No production provider was invoked.

| Injected condition | Observed result |
|---|---|
| Wrong response structure in first pair | Recovered all eight missing entries while preserving the other eight |
| Only the first paper returned answers | Requested only the twelve missing entries and recovered them when the fixture supplied valid excerpts |
| Second batch timed out | Preserved the first eight entries and marked the result partial |
| Focused preset with three missing papers | Recovered all three missing entries from the fixture |
| Answer only when the labeled phrase was selected | 14/16 on the section index, 13/16 on the legacy index, unchanged when reversed |

The final row measures actual marker availability. The other rows exercise recovery behavior when the fixture supplies evidence. The section-index misses remain the BART-large generator description and 100-token prompt configuration. The test cannot establish that the live provider will make good selections or that all claims are entailed.
