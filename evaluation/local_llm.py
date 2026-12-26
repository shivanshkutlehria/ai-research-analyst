"""Run real, offline comparison generation on public PDFs with a local llama.cpp server.

Start llama-server on loopback port 8286 with an instruction model and at least
8192 context tokens. MiniLM weights must be cached or downloadable. No cloud keys.
The CPU benchmark excludes inference time from the production deadline.
"""
import argparse
import json
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage

from core import agent, comparison, slots
from core.adaptive import select
from core.ingest import chunk_documents
from evaluation.four_papers import PRESETS
from evaluation.overview import Chroma, MiniLM, extract_text_from_pdf, section_chunks


class LocalModel:
    def __init__(self):
        self.calls = 0
        self.elapsed = 0
        self.tokens = 0

    def clock(self):
        return monotonic() - self.elapsed

    def bind(self, **kwargs):
        self.options = kwargs
        return self

    def invoke(self, messages):
        self.calls += 1
        assert self.calls <= 3
        body = {
            "messages": [{"role": "system" if m.type == "system" else "user", "content": m.content}
                         for m in messages],
            "temperature": 0, "seed": 42, "repeat_penalty": 1.1,
            "max_tokens": min(512, self.options.get("max_tokens", 350)),
            "response_format": self.options["response_format"],
        }
        start = monotonic()
        response = httpx.post("http://127.0.0.1:8286/v1/chat/completions", json=body,
                              timeout=900, trust_env=False)
        self.elapsed += monotonic() - start
        response.raise_for_status()
        data = response.json()
        self.tokens += data["usage"]["total_tokens"]
        choice = data["choices"][0]
        print(json.dumps({"finish": choice["finish_reason"], "draft": choice["message"]["content"]}), flush=True)
        return AIMessage(content=choice["message"]["content"],
                         response_metadata={"finish_reason": choice["finish_reason"]})


def schema_options(model, schema):
    # Keep the small CPU model within the application's reference budget.
    for field in schema["properties"].values():
        if field["type"] == "object":
            props = field["properties"]
            props["passage_ids"]["maxItems"] = 3
            props["text"]["maxLength"] = 240
            if "detail" in props:
                props["detail"]["maxLength"] = 140
        elif field["type"] == "array":
            field["maxItems"] = 3
            field["items"]["properties"]["text"]["maxLength"] = 700
        else:
            field["maxLength"] = 300
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "comparison", "strict": True, "schema": schema}}}


def run(paths, questions, embeddings=None, limit=8, legacy=False):
    def limited(*args, **kwargs):
        return select(*args, **kwargs, limit=limit)

    store = Chroma(collection_name="local-" + uuid4().hex, embedding_function=embeddings or MiniLM())
    ids = []
    try:
        for path in paths:
            pages = extract_text_from_pdf(path)
            pid = pages[0].metadata["paper_id"]
            chunks = chunk_documents(pages) if legacy else section_chunks(pages)
            if pid in ids:
                raise ValueError("Use distinct papers")
            ids.append(pid)
            print(json.dumps({"paper": pid, "chunks": len(chunks)}), flush=True)
            store.add_documents(chunks, ids=[f"{pid}:{i}" for i in range(len(chunks))])
        for question in questions:
            model = LocalModel()
            with (patch("core.retriever.get_vectorstore", return_value=store),
                  patch.object(comparison, "select", limited),
                  patch("core.agent.get_llm", return_value=model),
                  patch.object(agent, "structured", schema_options),
                  patch.object(slots, "structured", schema_options),
                  patch.object(slots, "monotonic", model.clock)):
                if len(ids) == 1:
                    report = agent.ask(question, ids[0])
                    report.pop("chat_history")
                else:
                    report = comparison.compare(question, ids).model_dump()
            print(json.dumps({"question": question, "calls": model.calls, "tokens": model.tokens,
                              "inference_seconds": round(model.elapsed, 2),
                              "report": report}), flush=True)
    finally:
        store.delete_collection()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+")
    parser.add_argument("--question", action="append")
    parser.add_argument("--words", action="store_true", help="Use deterministic word vectors instead of MiniLM")
    parser.add_argument("--limit", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--legacy", action="store_true", help="Use the original page splitter")
    args = parser.parse_args()
    if len(args.pdfs) not in (1, 3, 4):
        parser.error("Use one PDF for analysis or three to four for batched comparison.")
    embeddings = None
    if args.words:
        from evaluation.compare_retrieval import LocalWords
        embeddings = LocalWords()
    defaults = (["What are the key findings of this paper?"] if len(args.pdfs) == 1 else
                [PRESETS[1], "What was the median commute time of the authors?"])
    run(args.pdfs, args.question or defaults, embeddings, args.limit, args.legacy)
