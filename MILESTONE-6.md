# Milestone 6 · Inspectable answers

Ask a question about a selected paper. Expand **Page N · View evidence** under a
claim to see the original passage. **Pages searched** lists all retrieved pages.
A page can be useful to the search without supporting any part of the final answer.

## Follow one question through the code

1. In core/agent.py, retrieval_query adds up to 400 characters from the previous
   user question for likely follow-ups such as “What was its duration?” This uses
   the existing account, paper and conversation scope without another model call.
   It is a heuristic. Repeating the subject can still improve ambiguous searches.
2. Retrieval drops unusable page labels and mismatched paper IDs. The prompt in
   prompts/qa_prompt.py asks for up to eight claims, each with a page and quote.
3. core/evidence.py checks the schema and matches the quote to a single retrieved
   passage on that page, allowing whitespace differences. The UI gets the source
   wording. Numeric tokens in each claim must appear in its excerpt. A mismatch
   rejects the whole draft to avoid publishing misleading partial answers.
4. POST /ask keeps answer, paper_id and pages_searched. The new claims array
   contains text, page and excerpt. A missing or invalid answer yields an empty
   array and a fallback message. Failed drafts stay out of conversation memory.
5. frontend/src/App.jsx renders native expandable sections and still accepts
   plain answers from the previous backend. No archive migration is required.

## Limits

A matching quote establishes provenance. It cannot prove the interpretation,
units, negation or causal relationship. The number check can reject correct
conversions and calculations. Support for JSON object mode is required from
the configured Groq model. Provider behavior and accuracy need a live evaluation.
