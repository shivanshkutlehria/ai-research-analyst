"""Isolated comparison benchmark. Only --live sends document content to providers."""
import argparse
import json
import math
import statistics
import unicodedata
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core import comparison
from core.adaptive import plan, select
from core.ingest import chunk_documents, extract_text_from_pdf, section_chunks
from core.overview import QUESTION, TOPICS

CASES = json.loads(Path(__file__).with_name("overview_cases.json").read_text())
PAIRS = (("sample", "ieee"), ("rag", "prompt"))


class MiniLM(Embeddings):
    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self.encoder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts):
        return [v.tolist() for v in self.encoder(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def matches(doc, target):
    page, phrase = target
    return doc.metadata["page"] == page and normalize(phrase) in normalize(doc.page_content)


def assess(chunks, targets, tagged=True):
    rows = []
    for topic, target in zip(TOPICS, targets, strict=True):
        candidates = [c for c in chunks if not tagged or topic in c.metadata["topics"]]
        ranks = [i for i, c in enumerate(candidates, 1) if matches(c, target)]
        rows.append(dict(topic=topic, target_page=target[0],
                         pages=[c.metadata["page"] for c in candidates],
                         matches=len(ranks), first=ranks[0] if ranks else None,
                         anywhere=any(matches(c, target) for c in chunks)))
    return rows


def summary(rows):
    total = sum(len(r["pages"]) for r in rows)
    return dict(targets=len(rows), hits=sum(bool(r["first"]) for r in rows),
                anywhere=sum(r["anywhere"] for r in rows),
                precision=sum(r["matches"] for r in rows) / total if total else None,
                recall=sum(bool(r["first"]) for r in rows) / len(rows),
                mrr=statistics.mean(1/r["first"] if r["first"] else 0 for r in rows))


def latency(samples):
    return dict(n=len(samples), median_ms=round(statistics.median(samples), 2),
                p95_ms=round(sorted(samples)[math.ceil(.95 * len(samples))-1], 2))


def retrieve(store, ids, mode):
    if mode == "broad":
        vector = store.embeddings.embed_query(QUESTION)
        return [store.similarity_search_by_vector(vector, k=8, filter={"paper_id": pid})
                for pid in ids]
    vectors = plan(store, QUESTION)
    return [select(store, pid, vectors, QUESTION, qualifications=[], hybrid=False) for pid in ids]


def measure(store, pair, mode, repeats):
    ids = [CASES[name]["sha256"] for name in pair]
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        groups = retrieve(store, ids, mode)
        samples.append((perf_counter() - start) * 1000)
    rows = []
    for name, pid, chunks in zip(pair, ids, groups, strict=True):
        if any(c.metadata["paper_id"] != pid for c in chunks):
            raise ValueError("Cross-paper leakage")
        rows.extend(dict(paper=name, **row) for row in
                    assess(chunks, CASES[name]["targets"], mode == "adaptive"))
    return dict(mode=mode, papers=pair, timing=latency(samples), rows=rows,
                characters=sum(len(c.page_content) for group in groups for c in group),
                **summary(rows))



def live_report(store, pair):
    """Observe the real comparison graph without accessing the user's library."""
    ids = [CASES[name]["sha256"] for name in pair]
    trace = {}
    invoke = comparison.workflow.invoke

    def capture(state):
        result = invoke(state)
        trace.update(usage=result.get("usage") or None, diagnostics=dict(result["stats"]))
        return result

    start = perf_counter()
    with patch("core.retriever.get_vectorstore", return_value=store), patch.object(
        comparison.workflow, "invoke", side_effect=capture
    ):
        try:
            report = comparison.compare(QUESTION, ids)
        except (comparison.ComparisonOutputError, comparison.ComparisonLimited,
                comparison.GroqError, TimeoutError) as exc:
            trace["error"] = type(exc).__name__
        else:
            trace["report"] = report.model_dump()
            trace["accepted"] = sum(len(r.evidence) for r in report.findings)
    return dict(papers=pair, elapsed_ms=round((perf_counter()-start)*1000, 2), **trace)


def run(args):
    files = dict(zip(CASES, args.pdfs, strict=True))
    pages = {name: extract_text_from_pdf(path) for name, path in files.items()}
    for name, docs in pages.items():
        case = CASES[name]
        if docs[0].metadata["paper_id"] != case["sha256"]:
            raise ValueError(f"Unexpected PDF for {name}")
        for target in case["targets"]:
            if not any(matches(c, target) for c in docs):
                raise ValueError(f"Missing label in {name}: {target}")
    if args.live:
        from core.embeddings import TimedEmbeddings
        docs_model, query_model = [TimedEmbeddings(model="gemini-embedding-001",
                                    task_type="RETRIEVAL_" + role) for role in ("DOCUMENT", "QUERY")]
    else:
        docs_model = query_model = MiniLM()
    results = []
    for split in ([section_chunks] if args.live else [chunk_documents, section_chunks]):
        name = "overview-" + uuid4().hex
        writer = Chroma(collection_name=name, embedding_function=docs_model)
        try:
            start = perf_counter()
            counts = {}
            for key, docs in pages.items():
                chunks = split(docs)
                counts[key] = len(chunks)
                for target in CASES[key]["targets"]:
                    if not any(matches(c, target) for c in chunks):
                        raise ValueError(f"Label lost in {split.__name__} for {key}: {target}")
                for i in range(0, len(chunks), 32):
                    batch = chunks[i:i+32]
                    writer.add_documents(batch, ids=[f"{CASES[key]['sha256']}:{j}"
                                                     for j in range(i, i+len(batch))])
            store = Chroma(collection_name=name, embedding_function=query_model)
            result = dict(index=split.__name__, chunks=counts, runs=[],
                          index_seconds=round(perf_counter()-start, 2))
            for pair in PAIRS:
                for mode in ("broad", "adaptive"):
                    result["runs"].append(measure(store, pair, mode, args.repeats))
            if args.live:
                result["generation"] = [live_report(store, pair) for pair in PAIRS]
            results.append(result)
        finally:
            writer.delete_collection()
    return dict(model="gemini-embedding-001" if args.live else "all-MiniLM-L6-v2",
                question=QUESTION, indexes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs=4, metavar="PDF", help="sample, IEEE, RAG, prompt tuning")
    parser.add_argument("--live", action="store_true", help="send all PDFs to Gemini and passages to Groq")
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.live else 10
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(json.dumps(run(args), indent=2))
