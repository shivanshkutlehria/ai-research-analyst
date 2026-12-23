"""Offline two-paper smoke test. No external model calls or persistent collections.

Run python -m evaluation.compare_retrieval path/to/sample.pdf path/to/IEEE_conference_paper.pdf
Markers were selected by reading these PDFs. They are not an independent test set.
"""

import hashlib
import json
import math
import re
import sys
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core.adaptive import plan, select
from core.comparison import compare, generate
from core.ingest import chunk_documents, extract_text_from_pdf, section_chunks
from core.overview import QUESTION, TOPICS
from core.qualification import notices


class LocalWords(Embeddings):
    """Fixed binary word vectors for reproducibility. Does not emulate Gemini."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * 1024
        for word in re.findall("[a-z]{4,}", text.lower()):
            digest = hashlib.md5(word.rstrip("s").encode(), usedforsecurity=False).hexdigest()
            vector[int(digest[:6], 16) % len(vector)] = 1.0
        scale = math.sqrt(sum(vector)) or 1
        return [x / scale for x in vector]


MARKERS = [
    [
        "Do students engage",
        "semi-structured interview",
        "smartphones were the most often",
        "small number of participants",
    ],
    [
        "This paper proposes a",
        "system operationalizes learning",
        "illustrative/sample",
        "pilot is underpowered",
    ],
]


def exercise(store, order, expected, indexed):
    simulated_copies = []

    def oracle(messages):
        passages = json.loads(messages[-1].content)["passages"]
        rows = []
        for j, topic in enumerate(TOPICS):
            entries = []
            for i, pid in enumerate(order, 1):
                marker = expected[pid][j]
                hit = next(
                    (
                        p
                        for p in passages
                        if p["source"] == i and topic in p["topics"] and marker in p["text"]
                    ),
                    None,
                )
                if hit:
                    # Simulate the five problematic cells from the screenshot with
                    # real passage text, not a claim to have the original LLM draft.
                    copy = expected[pid] == MARKERS[0] or j == 0
                    if copy:
                        assert len(hit["text"]) > 140
                        simulated_copies.append((topic, hit["passage_id"], marker))
                    entries.append(
                        {"passage_ids": [hit["passage_id"]], "text": hit["text"] if copy else marker}
                    )
            rows.append({"topic": topic, "comparison": "", "evidence": entries})
        print("Passage characters", sum(len(p["text"]) for p in passages))
        return Mock(content=json.dumps({"findings": rows}))

    def rewrite(messages):
        payload = json.loads(messages[-1].content)
        slots = payload["missing"]
        assert len(slots) == len(simulated_copies) == 5
        rows = []
        for topic in TOPICS:
            entries = []
            for t, pid, marker in simulated_copies:
                if topic == t:
                    assert any(s["topic"] == topic and pid in s["allowed"] for s in slots)
                    entries.append({"text": marker, "passage_ids": [pid]})
            rows.append({"topic": topic, "evidence": entries, "comparison": ""})
        return Mock(content=json.dumps({"findings": rows}))

    with (
        patch("core.retriever.get_vectorstore", return_value=store),
        patch("core.agent.get_llm") as model,
    ):
        model.return_value.invoke.side_effect = oracle
        model.return_value.bind.return_value.invoke.side_effect = rewrite
        report = compare(QUESTION, order)
        model.return_value.bind.return_value.invoke.assert_called_once()
        model.return_value.invoke.assert_called_once()
    for j, row in enumerate(report.findings):
        print(row.topic, [(item.source, item.page) for item in row.evidence])
        assert len(row.evidence) == 2
        assert row.comparison
        if row.topic == "Key findings":
            assert sum(e.presentation == "illustrative" for e in row.evidence) == 1
        for item in row.evidence:
            pid = order[item.source - 1]
            assert expected[pid][j] in " ".join(item.excerpt.split())
            assert any(
                item.page == c.metadata["page"] and item.excerpt in c.page_content for c in indexed[pid]
            )


def replay_incident(order, indexed, ieee):
    """Stress the validator separately from retrieval with real table and qualification text."""
    groups = []
    warnings = []
    entries = []
    for n, pid in enumerate(order):
        docs = indexed[pid]
        marker = "Accuracy 0.86" if pid == ieee else "smartphones were the most often"
        hit = next(c for c in docs if marker in " ".join(c.page_content.split()))
        groups.append(
            [hit.model_copy(update={"metadata": {**hit.metadata, "topics": ["Key findings"]}})]
        )
        warnings.append(notices(docs))
        text = "Accuracy 0.86" if pid == ieee else "Smartphones were the most often used devices."
        entries.append({"passage_ids": ["AB"[n] + "1"], "text": text})
    row = {
        "topic": "Key findings",
        "comparison": "The pilot achieved 0.86 accuracy.",
        "evidence": entries,
    }
    with patch("core.agent.get_llm") as model:
        model.return_value.invoke.return_value.content = json.dumps({"findings": [row]})
        result = generate([], groups, True, warnings)[2]
        model.return_value.invoke.assert_called_once()
    assert len(result.evidence) == 2
    item = next(e for e in result.evidence if order[e.source - 1] == ieee)
    pages = [item.page, *(c.page for c in item.additional)]
    print("Illustrative table and caveats", pages)
    assert item.presentation == "illustrative" and item.page == 7
    assert 6 in pages and 8 in pages
    assert "0.86" not in item.text + result.comparison
    assert all(
        any(c.page == d.metadata["page"] and c.excerpt in d.page_content for d in indexed[ieee])
        for c in item.additional
    )


def run(paths):
    docs = [extract_text_from_pdf(p) for p in paths]
    ids = [pages[0].metadata["paper_id"] for pages in docs]
    expected = dict(zip(ids, MARKERS, strict=True))
    for split in (chunk_documents, section_chunks):
        print(split.__name__)
        store = Chroma(collection_name="offline-" + uuid4().hex, embedding_function=LocalWords())
        try:
            indexed = {pid: split(pages) for pid, pages in zip(ids, docs)}
            for pid, chunks in indexed.items():
                store.add_documents(chunks, ids=[f"{pid}:{i}" for i in range(len(chunks))])
            for pid in ids:
                for question in (
                    "Show the abstract",
                    "Explain the methodology",
                    "What are the limitations?",
                ):
                    passages = select(store, pid, plan(store, question), question, limit=5)
                    print(question, [c.metadata["page"] for c in passages])
                    assert passages
                    if "abstract" in question:
                        assert all(c.metadata["section"] == "abstract" for c in passages)
                        assert "introduction" not in " ".join(c.page_content.lower() for c in passages)
                    else:
                        target = expected[pid][1 if "methodology" in question else 3]
                        assert any(target in " ".join(c.page_content.split()) for c in passages)
            question = "How many students were interviewed?"
            hits = select(store, ids[0], plan(store, question), question)
            assert len(hits) == 1 and "20" in hits[0].page_content
            for order in (ids, ids[::-1]):
                exercise(store, order, expected, indexed)
                replay_incident(order, indexed, ids[1])
        finally:
            store.delete_collection()


if __name__ == "__main__":
    run(sys.argv[1:])
