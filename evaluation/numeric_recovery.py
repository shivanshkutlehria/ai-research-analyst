"""Controlled comparison replay. Pin the passages so retrieval cannot mask validation errors."""
import argparse
import json
import re
from unittest.mock import patch

import httpx
from langchain_groq import ChatGroq

from core.comparison import compare
from core.overview import QUESTION, TOPICS
from core.qualification import notices
from evaluation.overview import CASES, extract_text_from_pdf, normalize

# Fixed page, source span, equivalent paraphrase, intentionally false claim.
CASES_85 = {
    "sample": (1, 1, "20 students", "The study involved twenty students.", "25 students participated."),
    "ieee": (2, 7, "Accuracy 0.86", "Illustrative accuracy was 86%.", "Recall was 86%."),
    "rag": (2, 1, "three open domain QA tasks", "3 open domain QA tasks", "4 open domain QA tasks"),
    "prompt": (1, 4, "100K steps", "100,000 steps", "100 steps"),
}


def span(pages, page, target, topic):
    doc = next(p for p in pages if p.metadata["page"] == page)
    text = doc.page_content
    # Keep original PDF whitespace in server citations.
    pattern = r"\s+".join(map(re.escape, target.split())).replace("fi", "(?:fi|ﬁ)")
    match = re.search(pattern, text, re.I)
    if not match:
        raise AssertionError((page, target))
    excerpt = text[max(0, match.start()-110):match.end()+100]
    return doc.model_copy(update={"page_content": excerpt, "metadata": {**doc.metadata, "topics": [topic]}})


def prepare(paths):
    papers = {}
    for (name, case), path in zip(CASES.items(), paths, strict=True):
        pages = extract_text_from_pdf(path)
        if pages[0].metadata["paper_id"] != case["sha256"]:
            raise ValueError("Expected sample, IEEE, RAG and prompt tuning in order")
        row, page, target, *_ = CASES_85[name]
        docs = [span(pages, p, phrase, topic) for (p, phrase), topic in zip(case["targets"], TOPICS, strict=True)]
        warnings = notices(docs) if name == "ieee" else []
        docs[row] = span(pages, page, target, TOPICS[row])
        papers[case["sha256"]] = name, docs, warnings
    return papers


REBIND_TEXT = "The data were collected from twenty students by means of a semi-structured interview."


def exercise(papers, ids, fault):
    names = [papers[pid][0] for pid in ids]
    targets = ("sample", "ieee") if fault == "swapped" else ("rag", "prompt")
    calls = []

    def select(store, pid, *args, qualifications=None, **kwargs):
        name, docs, warnings = papers[pid]
        if fault == "rebind" and name == "sample":
            decoy = docs[0].model_copy(update={"metadata": {**docs[0].metadata, "topics": ["Methods"]}})
            return [decoy, *docs]
        if qualifications is not None:
            qualifications.extend(warnings)
        return docs

    def respond(request):
        body = json.loads(request.content)
        data = json.loads(body["messages"][-1]["content"])
        allowed = data["allowed"]
        calls.append(set(allowed))
        if len(calls) == 3:
            expected = {letter + ("_key_findings" if name in ("rag", "ieee") else "_methods")
                        for letter, name in zip("ABCD", names) if name in targets}
            assert set(allowed) == expected and "quantities failed" in body["messages"][0]["content"]
            if fault == "limit":
                return httpx.Response(429, headers={"retry-after": "60"}, json={"error": {"message": "fixture"}})
        answer = {}
        for key, choices in allowed.items():
            name = names[ord(key[0])-65]
            row, _, _, valid, invalid = CASES_85[name]
            idx = [t.lower().replace(" ", "_") for t in TOPICS].index(key[2:])
            text = CASES[name]["targets"][idx][1]
            if row == idx:
                bad = name in targets and (
                    fault in ("wrong", "swapped") or (fault in ("limit", "repair") and len(calls) < 3))
                text = invalid if bad else valid
                if fault == "rebind" and name == "sample":
                    text = REBIND_TEXT
            answer[key] = {"text": text, "passage_ids": choices[:1]}
        return httpx.Response(200, json={
            "id": "offline", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(answer)}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatGroq(model="openai/gpt-oss-120b", api_key="offline", http_client=client, max_retries=0)
        with (patch("core.comparison_limits._until", 0), patch("core.retriever.get_vectorstore"),
              patch("core.comparison.plan", return_value={k: [1.] for k in ("methods", "findings")}),
              patch("core.comparison.select", select), patch("core.slots.select", return_value=[]),
              patch("core.agent.get_llm", return_value=model)):
            report = compare(QUESTION, ids)
    partial = fault in ("wrong", "limit", "swapped")
    assert report.incomplete == partial
    assert len(calls) == (2 if fault in ("equivalent", "rebind") else 3)
    assert sum(len(row.evidence) for row in report.findings) == (14 if partial else 16)
    assert len(report.candidates) == (2 if partial else 0)
    for i, name in enumerate(names, 1):
        row, page, phrase, valid, invalid = CASES_85[name]
        assert invalid not in report.model_dump_json()
        if partial and name in targets:
            item = next(c for c in report.candidates if c.source == i and c.topic == TOPICS[row])
            assert item.numeric_rejection
        else:
            item = next(c for c in report.findings[row].evidence if c.source == i)
            if name == "ieee":
                assert item.presentation == "illustrative"
            else:
                assert item.text == (REBIND_TEXT if fault == "rebind" and name == "sample" else valid)
        assert item.page == page and normalize(phrase) in normalize(item.excerpt)
    print(names[0], fault, len(calls), "calls,", 16-len(report.candidates), "entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs=4)
    data = prepare(parser.parse_args().pdfs)
    for order in [list(data), list(data)[::-1]]:
        for scenario in ["equivalent", "rebind", "repair", "wrong", "swapped", "limit"]:
            exercise(data, order, scenario)
