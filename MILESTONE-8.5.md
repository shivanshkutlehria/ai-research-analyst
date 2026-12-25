# Milestone 8.5 — Numerical validation and comparison recovery

## Incident

The recorded 8.4 four-paper request returned HTTP 200 after selecting 29 passages. It retained 14 entries. Two answers failed numerical validation and recovery encountered a rate limit. The logs omit the rejected wording. The PDF examples below reproduce plausible failure modes without claiming to reconstruct the original drafts.

## What changed

- In `core/quantities.py` and `core/comparison.py`, comparison entries match values, common units, metric names and scale within individual citations. Examples include three versus 3 QA tasks, 100K versus 100,000 steps and accuracy 0.86 versus 86% accuracy. Decimal math avoids rounding tolerances. Identifiers such as T5 no longer supply a standalone 5. Each claim can cite several passages from one source. Every recognized quantity must be present in one of them.
- In the three- and four-paper path, `core/slots.py` passes only the allowed IDs for that cell. A numerical mismatch may be corrected locally if another allowed passage contains the same sentence frame and ordered quantities. The server uses that passage as the actual citation. It never borrows a quantity from another paper.
- An unresolved numerical failure now keeps the cited document for the focused lookup and one optional retry. The prompt requests source notation or a supported qualitative answer. No failed retry overwrites an accepted entry. The budget stays at three model calls, with optional synthesis skipped after local numerical recovery.
- A failed or rate-limited retry leaves a partial report. `frontend/src/Comparison.jsx` explains the quantity problem and shows the cited passage as a suggestion via `Candidate.numeric_rejection`. Rejected wording stays out of the report, logs and synthesis.
- No changes to indexing, ownership, credentials, single-paper Q&A or storage. Two-paper comparison uses the new numerical checks and retains its existing draft and repair flow.

## Reproduction

Use the backend environment, the four PDFs matching `evaluation/overview_cases.json`, and the repository root. The first retrieval run may download MiniLM weights. The numeric replay requires no external models or credentials.

```sh
python -m unittest discover -s tests
set -- sample.pdf IEEE_conference_paper.pdf 2005.11401.pdf 2104.08691.pdf
python -m evaluation.compare_retrieval "$1" "$2"
python -m evaluation.four_papers "$@"
python -m evaluation.numeric_recovery "$@"
cd frontend
npm run lint && npm run build && npm test -- --workers=1
```

The original 32 cases exercise retrieval with both index formats and both paper orders. The strict section-index check still finds 14/16 labeled passages, compared with 13/16 for legacy. These are retrieval scores. The separate 12 numerical cases hold evidence fixed, use a Groq HTTP fixture, and repeat each condition in both orders.

| Numerical fixture | Calls | Retained entries |
| --- | ---: | ---: |
| Equivalent forms | 2 | 16/16 |
| Misdirected citation with matching same-topic sentence | 2 | 16/16 |
| Two rejected values corrected on retry | 3 | 16/16 |
| Wrong counts repeated on retry | 3 | 14/16 |
| Wrong sample size and metric repeated on retry | 3 | 14/16 |
| HTTP 429 on repair | 3 | 14/16 |

## Production follow-up

Check `normalized_number` (passes the new check while failing the old digit check), `rebound_citation`, `unsupported_number`, `repaired`, `numeric_suggestions`, `remaining` and `rate_limited` by request ID. A repeated rejection can count twice. The number of suggestions is the count of final unresolved numeric cells. Check the IEEE qualification and inspect each reported quantity against the actual citation.

These tests do not establish live Groq generation quality, Gemini ranking or full semantic entailment. The matcher uses a bounded English vocabulary and handles common decimal forms. Unrecognized units, complex ranges and scientific notation need manual review. The two missing section-index methods targets remain separate retrieval issues.
