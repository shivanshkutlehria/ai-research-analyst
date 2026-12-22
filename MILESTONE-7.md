# Milestone 7 · Multi-paper comparison

## Try it

Upload at least two different PDFs. Choose **Compare papers** from the sidebar.
If you were reading one paper, it starts selected. Choose up to four papers.
Pick Overview, Methods, Findings or Limitations, or edit the question directly.

Example question: “How were outcomes measured, and can the reported effects
be compared directly?”

Run the comparison. Read each topic across the source cards. Expand **View evidence**
to check the quoted text. The letters follow selection order. Pages searched are
listed separately for each paper. A missing passage means the retrieved text did
not provide a verified answer. Other parts of the PDF could still discuss it.

Paper Analysis restores the single-paper chat. Comparisons are independent
questions. Leaving the comparison view discards its result.

## What to learn

- **Authorization** — api/server.py accepts POST /compare with question and
  paper_ids (two to four distinct content digests). The server checks every
  membership before embedding anything. A missing or unauthorized paper returns
  404 for the entire request. api/limits.py shares the question quota and the
  endpoint uses the existing worker pool and deletion guards.
- **Balanced retrieval** — core/comparison.py embeds the question once and runs
  a filtered top-four Chroma search for each paper. A single global search might
  return only one study. This method gives each up to four passages but costs
  more local searches and a larger prompt. At most 16 passages of up to 1,200
  characters each go into one Groq request. No reindex or schema change is needed.
- **Attribution** — the model returns findings grouped by topic. Evidence uses
  one-based source numbers pointing into the ordered sources array. The server
  checks the excerpt against that source and page using core/evidence.py.
  A rejected entry suppresses the row synthesis. Valid entries can still be read.
  Numeric tokens in a synthesis must occur in the verified excerpts. These
  checks cannot prove interpretation, statistical comparability or causality.
- **UI state** — frontend/src/Comparison.jsx keeps the question, selected IDs
  and report separate from App.jsx chat state. Changing the selection clears
  the report. comparison.css lays the evidence cards out responsively.

## Test coverage

tests/test_api.py exercises PDF ingestion, ownership and swapped citations.
tests/test_comparison.py covers numerical checks, malformed output, retrieval
budgets and empty evidence. frontend/tests/library.spec.js exercises the selection
limits, duplicate filenames, presets, evidence expansion and returning to chat.
Provider and browser API calls are simulated. A live quality check is still needed.

## Navigation

The authenticated default is /analysis. Open /compare for the comparison workspace.
The sidebar stays mounted across both routes. Selecting a library title opens it in
analysis. On small screens, use Library to show account, upload and paper controls.
Browser Back and Forward use the History API. frontend/vercel.json rewrites both
paths to the React entry point so refresh and direct links work on Vercel.
