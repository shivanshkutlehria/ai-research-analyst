"""Benchmark public fixtures only. Run with python -m evaluation.run."""
import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())
PAPERS = {
    "attention": ("1706.03762", "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"),
    "bert": ("1810.04805", "5692a5514787a8c6727b4ff3b726a3385798bc68e12138d1d4af83947e2acf6e"),
}


def fixture(root, name):
    paper, digest = PAPERS[name]
    path = root / (name + ".pdf")
    if not path.exists():
        with urlopen(f"https://arxiv.org/pdf/{paper}", timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected PDF for {name}. Review labels before updating.")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong PDF for {name}")
    return path


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25(chunks):
    counts = [Counter(tokens(c.page_content)) for c in chunks]
    df = Counter(word for row in counts for word in row)
    lengths = [sum(row.values()) for row in counts]
    mean = statistics.mean(lengths)

    def rank(question):
        terms = set(tokens(question))

        def score(i):
            norm = 1.5 * (.25 + .75 * lengths[i] / mean)
            return sum(math.log((len(counts)+1)/(df[w]+.5)) * 2.5 * tf / (tf+norm)
                       for w in sorted(terms) if (tf := counts[i][w]))

        return [chunks[i] for i in sorted(range(len(chunks)), key=score, reverse=True)]
    return rank


def evidence(chunk, pages, target):
    return chunk.metadata["page"] in pages and any(
        alias.casefold() in chunk.page_content.casefold() for alias in target.split("|"))


def metrics(chunks, pages, target):
    if not pages:
        return {}
    rank = next((i for i, c in enumerate(chunks, 1) if evidence(c, pages, target)), None)
    return dict(hit=int(rank is not None), reciprocal_rank=1/rank if rank else 0,
                page_hit=int(any(c.metadata["page"] in pages for c in chunks)))


def live_query(question, pid):
    from core.agent import get_agent
    from langchain_core.callbacks import BaseCallbackHandler

    usage = []

    class Capture(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs):
            usage.append(response.generations[0][0].message.usage_metadata)

    result = get_agent().invoke(dict(question=question, paper_id=pid, chat_history=[],
        retrieved_chunks=[], context="", pages_searched=[], answer=""),
        config={"callbacks": [Capture()]})
    return result["retrieved_chunks"], dict(answer=result["answer"], usage=usage)


def run(root, live):
    from core import ingest
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    rows = []
    for name in PAPERS:
        path = fixture(root, name)
        docs = ingest.extract_text_from_pdf(path)
        variants = {"production": None} if live else {
            "800/100": ingest.chunk_documents(docs),
            "400/50": RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                separators=["\n\n", "\n", ". ", " "]).split_documents(docs)}
        if live:
            pid = ingest.ingest_paper(str(path))
        for variant, chunks in variants.items():
            cases = [case for case in CASES if case[1] == name]
            if not live:
                rank = bm25(chunks)
                for key, _, _, pages, target in cases:
                    if pages and not any(evidence(c, pages, target) for c in chunks):
                        raise ValueError(f"Missing reference evidence for {key}")
            for key, _, question, pages, target in cases:
                if not pages and not live:
                    continue
                started = time.perf_counter()
                hits, extra = live_query(question, pid) if live else (rank(question), {})
                elapsed = round(1000 * (time.perf_counter()-started), 3)
                for k in ([5] if live else [1, 3, 5]):
                    top = hits[:k]
                    rows.append(dict(case=key, variant=variant, k=k, ms=elapsed,
                        pages=[c.metadata["page"] for c in top],
                        **metrics(top, pages, target), **extra))
                    if live:
                        rows[-1]["passages"] = [c.page_content for c in top]
                        rows[-1]["cited_pages"] = list(map(int, re.findall(
                            r"(?i)page\s+(\d+)", extra["answer"])))
                        (root / "live.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use paid Gemini and Groq calls")
    args = parser.parse_args()
    root = Path("data/eval")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        from core import config, storage
        config.ARCHIVE_DIR = None
        config.DATA_DIR = Path(tmp)
        config.DB_DIR, config.PAPERS_DIR = Path(tmp)/"db", Path(tmp)/"papers"
        storage.prepare_storage()
        rows = run(root, args.live)
    if not args.live:
        (root / "offline.json").write_text(json.dumps(rows, indent=2))
    for v, k in sorted({(r["variant"], r["k"]) for r in rows}):
        group = [r for r in rows if r["variant"] == v and r["k"] == k and "hit" in r]
        print(v, k, {m: round(statistics.mean(r[m] for r in group), 3)
                     for m in ("page_hit", "hit", "reciprocal_rank", "ms")})


if __name__ == "__main__":
    main()
