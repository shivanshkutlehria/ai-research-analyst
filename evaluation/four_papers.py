"""Four-paper fault injection with actual PDF retrieval and an offline Groq HTTP fixture.

Pass the same four paths as evaluation.overview. Counts measure contract handling only.
"""
import argparse
import json
from unittest.mock import patch
from uuid import uuid4

import httpx
from langchain_groq import ChatGroq

from core.comparison import compare
from core.overview import QUESTION, TOPICS
from evaluation.overview import (
    CASES, Chroma, MiniLM, chunk_documents, extract_text_from_pdf, section_chunks, normalize,
)

PRESETS = [QUESTION, "Compare study designs, datasets, sample sizes and evaluation methods.",
           "Which findings agree or conflict? Explain any differences in how outcomes were measured.",
           "Compare the limitations acknowledged by the authors and the implications for generalization."]


class Fixture:
    """Model outputs are deliberately synthetic, never a quality or faithfulness score."""
    def __init__(self, fault, ids):
        by_id = {c['sha256']: c['targets'] for c in CASES.values()}
        self.targets = [by_id[pid] for pid in ids]
        self.fault = fault
        self.calls = 0

    def __call__(self, request):
        self.calls += 1
        body = json.loads(request.content)
        fmt = body["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        data = json.loads(body["messages"][-1]["content"])
        assert set(schema["required"]) == set(data["allowed"])
        assert not schema["additionalProperties"]
        answer = {}
        for key, ids in data["allowed"].items():
            assert all(pid.startswith(key[0]) for pid in ids)
            allowed = schema["properties"][key]["properties"]["passage_ids"]["items"]["enum"]
            assert ids == allowed
            # Exercise the citation boundary with a real span, without inventing a fact.
            pid = ids[0]
            answer[key] = dict(passage_ids=[pid], text=data["passages"][pid])
            if self.fault == "markers":
                row = [t.lower().replace(" ", "_") for t in TOPICS].index(key[2:])
                target = self.targets[ord(key[0])-65][row][1]
                hit = next((p for p in ids if normalize(target) in normalize(data["passages"][p])), None)
                answer[key] = (dict(passage_ids=[hit], text=target) if hit else
                               dict(passage_ids=[], text=""))
            assert set(schema["properties"][key]["required"]) == {"passage_ids", "text", "detail"}
            answer[key]["detail"] = ""
        if self.calls == 1 and self.fault == "envelope":
            answer = {"unexpected": []}
        if self.calls <= 2 and self.fault == "omission":
            answer = {k: v for k, v in answer.items() if k[0] == "A"}
        if self.calls == 2 and self.fault == "timeout":
            raise httpx.ReadTimeout("simulated", request=request)
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(answer)}}],
        })


def exercise(store, ids, indexed, question, fault):
    fixture = Fixture(fault, ids)
    with httpx.Client(transport=httpx.MockTransport(fixture)) as client:
        model = ChatGroq(model="openai/gpt-oss-120b", api_key="offline",
                         model_kwargs={"response_format": {"type": "json_object"}},
                         http_client=client, max_retries=0)
        with patch("core.retriever.get_vectorstore", return_value=store), patch(
            "core.agent.get_llm", return_value=model
        ):
            report = compare(question, ids)
    assert fixture.calls <= 3
    if question == QUESTION:
        assert [r.topic for r in report.findings] == list(TOPICS)
    expected = {1, 2} if fault == "timeout" else {1, 2, 3, 4}
    for row in report.findings:
        if fault != "markers":
            assert {item.source for item in row.evidence} == expected, (fault, row.topic, [e.source for e in row.evidence])
        for item in row.evidence:
            chunks = indexed[ids[item.source-1]]
            if fault == "markers":
                page, phrase = fixture.targets[item.source-1][TOPICS.index(row.topic)]
                assert item.page == page and normalize(phrase) in normalize(item.excerpt)
            for citation in [item, *item.additional]:
                assert any(c.metadata["page"] == citation.page and citation.excerpt in c.page_content
                           for c in chunks)
            if row.topic == "Key findings" and ids[item.source-1] == CASES["ieee"]["sha256"]:
                assert item.presentation == "illustrative"
    count = sum(len(r.evidence) for r in report.findings)
    if fault == "markers":
        assert count >= 13, "Fewer strict markers than the legacy retrieval baseline"
    return dict(fault=fault, calls=fixture.calls, entries=count)


def run(paths, embeddings=None):
    pages = [extract_text_from_pdf(p) for p in paths]
    ids = [p[0].metadata["paper_id"] for p in pages]
    if ids != [case["sha256"] for case in CASES.values()]:
        raise ValueError("Expected sample, IEEE, RAG and prompt tuning PDFs in order")
    model = embeddings or MiniLM()
    for split in (section_chunks, chunk_documents):
        store = Chroma(collection_name="faults-" + uuid4().hex, embedding_function=model)
        try:
            indexed = {pid: split(p) for pid, p in zip(ids, pages, strict=True)}
            for pid, docs in indexed.items():
                store.add_documents(docs, ids=[f"{pid}:{i}" for i in range(len(docs))])
            for order in [ids, ids[::-1]]:
                for q in PRESETS:
                    for fault in (["none", "envelope", "omission", "timeout", "markers"] if q == QUESTION else ["omission"]):
                        print(split.__name__, "forward" if order == ids else "reverse", q.split()[:3],
                              exercise(store, order, indexed, q, fault), flush=True)
        finally:
            store.delete_collection()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs=4)
    run(parser.parse_args().pdfs)
