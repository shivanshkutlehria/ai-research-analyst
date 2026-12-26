# Milestone 8.6 — Partial answers and separate numerical checks

## Why the previous release could show evidence beside an empty answer

In the 8.5 Overview request, four drafted answers failed the quantity check and the repair hit a provider limit. In a different request the model explicitly left two papers blank, then left them blank again after a new lookup. A suggested passage is a retrieval result. It does not prove what the model wrote or why a response failed.

## Single-paper analysis

The screenshot shows that retrieval returned pages 5, 6 and 7. The two observed production requests returned HTTP 200. The deployed version logged no claim-level reasons, so the exact cause of either response remains unknown.

The old validator rejected the whole list if one page, copied excerpt, or number failed. That behavior was reproducible with a mixed draft on any paper. A copied excerpt can fail on punctuation or a paraphrase even when the PDF has the answer.

The current prompt gives each retrieved passage an ID. For the supported GPT-OSS models, the request constrains the ID to the current set through a JSON schema. Other models keep JSON mode. The server resolves the page and excerpt, checks quantities and accepts each valid claim independently. Old-style replies still need an exact excerpt. The selected paper filter remains in place. No extra model calls, migrations or re-uploads are required.

An empty draft, a malformed response, an invalid ID and a rejected quantity now have separate counters. Logs omit questions, paper contents and generated text. A claim can still be wrong even if its citation exists and every quantity matches. The checks do not prove semantic support.

## Comparison decisions

- A broad comparison can be answered one aspect at a time. A study can describe a method even if it has no dataset or participant count. The prompt asks for each paper's own contribution, independent of the other papers. Narrow questions still require the requested fact.
- In three- and four-paper extraction, the model supplies a self-contained answer and a separate optional numerical detail using the same allowed citations. The strict schema requires the detail field, with an empty string for no detail. Old replies without that field still work.
- The backend checks the main answer first. If the optional detail fails, it keeps the independently valid answer. A bad number in the main answer still fails validation. The backend never strips digits out of an existing sentence. The qualification rules still apply to illustrative data.
- A specific human cohort can support a generic participant count. The reverse inference is unsafe. Dates, training steps and durations cannot supply a participant count. This is a limited English-language rule. Context such as study arms, exclusions and subgroups still requires review.
- Generic placeholders such as “Not specified” are abstentions. A retry receives task-specific guidance and a fresh passage for explicit abstentions. It can still decline when the evidence does not answer the question. The maximum remains three model calls. Two-paper comparisons retain the joint draft route with revised guidance and the shared quantity matcher.
- Diagnostics distinguish initial abstentions, unresolved abstentions, optional details retained or dropped, and unresolved numerical rejections. An attempt counter can exceed the number of affected papers. No raw generated answers are logged in the app.

## Single-paper results with real model responses

The question was “What are the key findings of this paper?” Both checks used local MiniLM retrieval and Qwen2.5-1.5B-Instruct generation. The first run on ResNet echoed the prompt example and attached a real page. The revised prompt describes the fields without giving a sample answer, and a regression test rejects the observed placeholder.

| Paper | Final response | Review |
| --- | --- | --- |
| sample.pdf | Three claims on pages 5, 6 and 7 using the original splitter | Page 7 supports 13 interviewees (65%) using their devices most often during leisure time. Page 6 describes learning tools. Page 5 lists themes and adds little. |
| Deep Residual Learning for Image Recognition | Three claims on page 12 using the section index | The ensemble achieved 9.0% top-5 localization error and a 64% relative error reduction. The other two statements concern training. The response missed other central results. |

Both runs used one generation call each. Replaying the six claims through the final checks retained all six. The content is traceable, but the model still mixes findings and methods. These runs cannot establish how frequently the deployed Groq and Gemini combination will abstain. Hosted credentials were unavailable locally, and production was left unchanged.

## What the checks measured

- All 87 automated tests passed, including the offline Groq HTTP request check. This verifies the request structure without calling the provider.

- The original four papers were exercised with both the legacy and section indexes. In eight single-paper checks a synthetic valid extract survived alongside a deliberately invalid ID. These verify citation routing only.
- The four-paper fault suite exercises 32 combinations of question, paper order, index and provider behavior. Its injected drafts test recovery. Strict source markers were present for 14 of 16 targets on the section index and 13 of 16 on the legacy index. Twelve separate numerical recovery cases cover equivalent quantities, correction, wrong values, swapped metrics and rate limiting.
- A local Qwen2.5-1.5B-Instruct Q4_K_M run used four additional public papers on gravitational waves, residual networks, cosmology and GPT-3. CPU constraints limited the initial comparison to one retrieved passage per paper with local word vectors. The 8.5 methods run kept two entries. The first 8.6 run kept three. The two runs retrieved different passages, so the counts cannot isolate the effect of the prompt.
- Replaying the recorded drafts through the final validator retained four quotations on PDF pages 4, 7, 10 and 47 respectively. The previously dropped LIGO sentence contained its own references [61] and [62]. Each quotation was checked against the source. The ResNet and cosmology snippets were vague and GPT-3 returned a table. There were zero independent summaries in this replay. Coverage alone would overstate performance.
- On an unanswerable question about the authors’ median commute time, the model produced unrelated statements, including an invented number in a detail. Two unrelated entries survived before the relevance check. On replay the new check rejected all four initial drafts. It uses word overlap for specific English questions beginning with “what” or “which” followed by a form of “be”. It may miss paraphrases or fail to catch unrelated answers in other question forms.

## Reproduce the local generation check

Run a local llama.cpp server on loopback port 8286 with a model supporting chat templates. The evaluation script supplies the JSON schema to the server and uses actual model output. It exercises PDF extraction, section splitting, temporary Chroma indexing, the comparison graph and response validation. The test excludes local CPU inference time from the hosted deadline. Its latency is not comparable with production.

    llama-server -m model.gguf --host 127.0.0.1 --port 8286 -c 8192 -np 1 -t 1 -tb 1
    python -m evaluation.local_llm sample.pdf --legacy
    python -m evaluation.local_llm 1512.03385.pdf
    python -m evaluation.local_llm 1602.03837.pdf 1512.03385.pdf 1906.11255.pdf 2005.14165.pdf --words --limit 1

Use public test documents only. The tool prints source excerpts for review. The --words flag uses the existing local word vectors. Omit it to use MiniLM. No changes to the production model, Gemini embeddings, index, or user library are required.

Review answers against their citations. Report both coverage and whether the statement actually follows from the text. A high answer count alone is not a success criterion.
