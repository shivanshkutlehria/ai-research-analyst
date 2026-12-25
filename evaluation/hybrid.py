"""Compare selectors on identical embeddings, topic labels and candidate budgets."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from langchain_chroma import Chroma
from evaluation.overview import (
    CASES, PAIRS, MiniLM, QUESTION, assess, chunk_documents,
    extract_text_from_pdf, latency, matches, plan, section_chunks, select, summary,
)

HOLDOUT = json.loads(Path(__file__).with_name("holdout.json").read_text())
EXTRA = json.loads(Path(__file__).with_name("alternatives.json").read_text())


class CrossEncoder:
    """Optional benchmark only. No server-side downloads or model initialization."""
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.model = ort.InferenceSession(str(directory / "model_quint8_avx2.onnx"),
                                          sess_options=options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=320)
        self.tokenizer.enable_padding()

    def __call__(self, question, texts):
        import numpy as np

        pairs = self.tokenizer.encode_batch([(question, t) for t in texts])
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        inputs = {x.name: np.asarray([getattr(p, fields[x.name]) for p in pairs], dtype=np.int64)
                  for x in self.model.get_inputs()}
        return self.model.run(None, inputs)[0].flatten().tolist()


def expanded(chunks, targets, extra):
    rows = assess(chunks, targets)
    for row, primary, alternate in zip(rows, targets, extra, strict=True):
        candidates = [c for c in chunks if row["topic"] in c.metadata["topics"]]
        def valid(c):
            return matches(c, primary) or matches(c, alternate)
        ranks = [i for i, c in enumerate(candidates, 1) if valid(c)]
        row.update(first=ranks[0] if ranks else None, matches=len(ranks),
                   anywhere=any(valid(c) for c in chunks))
    return rows


def evaluate(store, cases, vectors, pair, mode, repeats, encoder):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        groups = [select(store, cases[n]["sha256"], vectors, QUESTION, qualifications=[],
                         hybrid=mode != "8.2", rerank=encoder if mode == "cross" else None)
                  for n in pair]
        times.append((perf_counter()-start)*1000)
    strict, flexible = [], []
    for n, docs in zip(pair, groups, strict=True):
        if any(c.metadata["paper_id"] != cases[n]["sha256"] for c in docs):
            raise ValueError("Wrong source")
        targets = cases[n]["targets"]
        strict.extend(dict(paper=n, **r) for r in assess(docs, targets))
        if n in EXTRA:
            flexible.extend(dict(paper=n, **r) for r in expanded(docs, targets, EXTRA[n]))
    return dict(pair=pair, mode=mode, strict=summary(strict), timing=latency(times),
                expanded=summary(flexible) if flexible else None, rows=strict, alternate_rows=flexible)


def run(paths, repeats, encoder=None, embeddings=None, live=False):
    cases = CASES if len(paths) == 4 else {**CASES, **HOLDOUT}
    pairs = PAIRS if len(paths) == 4 else (*PAIRS, tuple(HOLDOUT))
    pages = {}
    for (n, case), path in zip(cases.items(), paths, strict=True):
        pages[n] = extract_text_from_pdf(path)
        if pages[n][0].metadata["paper_id"] != case["sha256"]:
            raise ValueError(f"Wrong PDF for {n}")
    if live:
        from core.embeddings import TimedEmbeddings
        writer_model, query_model = [TimedEmbeddings(model="gemini-embedding-001",
                                    task_type="RETRIEVAL_" + role) for role in ("DOCUMENT", "QUERY")]
    else:
        writer_model = query_model = embeddings or MiniLM()
    results = []
    for split in (chunk_documents, section_chunks):
        name = "hybrid-" + uuid4().hex
        store = Chroma(collection_name=name, embedding_function=query_model)
        try:
            writer = Chroma(collection_name=name, embedding_function=writer_model)
            for n, p in pages.items():
                chunks = split(p)
                for target in cases[n]["targets"] + EXTRA.get(n, []):
                    if not any(matches(c, target) for c in chunks):
                        raise ValueError(f"Missing target {n} {target}")
                for i in range(0, len(chunks), 32):
                    batch = chunks[i:i+32]
                    writer.add_documents(batch, ids=[f"{cases[n]['sha256']}:{i+j}" for j in range(len(batch))])
            vectors = plan(store, QUESTION)
            for pair in pairs:
                for mode in ["8.2", "hybrid"] + (["cross"] if encoder else []):
                    row = evaluate(store, cases, vectors, pair, mode,
                                   1 if mode == "cross" else repeats, encoder)
                    results.append(dict(index=split.__name__, **row))
        finally:
            store.delete_collection()
    return dict(model="gemini-embedding-001" if live else "all-MiniLM-L6-v2",
                timing_scope="selection only, shared precomputed query vectors", runs=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdfs", nargs="+", help="sample, IEEE, RAG, prompt tuning, optionally LoRA and DPR")
    p.add_argument("--cross", type=Path)
    p.add_argument("--gemini", action="store_true", help="Send all PDF chunks and queries to Google")
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    if len(args.pdfs) not in (4, 6) or args.repeats < 1:
        p.error("Supply four or six PDFs and positive repeats")
    print(json.dumps(run(args.pdfs, args.repeats, CrossEncoder(args.cross) if args.cross else None,
                         live=args.gemini), indent=2))
