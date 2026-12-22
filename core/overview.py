"""Supplement semantic retrieval with section evidence from the same paper."""
import re

from langchain_core.documents import Document

QUESTION = "Compare the objectives, methods, key findings and limitations of these papers."
TOPICS = ("Objectives", "Methods", "Key findings", "Limitations")


def is_overview(question):
    return " ".join(question.split()).casefold().rstrip(".?") == QUESTION.casefold().rstrip(".")


def heading(title):
    return re.compile(
        rf"^[ \t]*(?:(?:[IVX]+|\d+(?:\.\d+)*)\.?[ \t]+)?(?:{title})[ \t]*(?=$|[—:])",
        re.I | re.M,
    )


# Prefer a heading with body text over the same heading at an overlap boundary.
SECTIONS = (
    (heading("abstract"), re.compile(r"\b(?:this (?:paper|study) (?:proposes|investigates))\b", re.I)),
    (heading(r"(?:research problem & )?(?:objectives?|research questions?|aims?)"),
     re.compile(r"\b(?:aim|objective|purpose) of (?:this|the) study\b", re.I)),
    (heading(r"(?:materials and )?methods?|methodology"),),
    (heading(r"experimental design(?: & evaluation)?|study design|data collection|participants"),),
    (heading(r"(?:key )?(?:results|findings)(?: and discussion)?"),
     re.compile(r"\b(?:results|findings) (?:show|indicate|demonstrate)\w*\b", re.I)),
    (heading(r"(?:study )?limitations?(?: and future work)?"),
     re.compile(r"\b(?:has|have|several|some|study) limitations\b", re.I)),
)


def eligible(chunk, pid):
    page = chunk.metadata.get("page")
    return (chunk.metadata.get("paper_id") == pid and type(page) is int
            and page > 0 and bool(chunk.page_content.strip()))


def overview_chunks(store, pid, hits):
    data = store.get(where={"paper_id": pid}, include=["documents", "metadatas"])
    candidates = []
    for text, meta in zip(data["documents"], data["metadatas"]):
        if text and meta:
            chunk = Document(page_content=text, metadata=meta)
            if eligible(chunk, pid):
                candidates.append(chunk)

    selected = {}
    for patterns in SECTIONS:
        ranked = []
        for chunk in candidates:
            for priority, pattern in enumerate(patterns):
                match = pattern.search(chunk.page_content)
                if match:
                    body = len(chunk.page_content) - match.end()
                    if body >= 150:
                        ranked.append(((priority, chunk.metadata["page"], -body if priority == 0 else 0, chunk.page_content), chunk))
                    break
        if ranked:
            best = min(ranked, key=lambda pair: pair[0])[1]
            selected[best.metadata["page"], best.page_content] = best
    for chunk in hits:
        selected[chunk.metadata["page"], chunk.page_content] = chunk
    return list(selected.values())[:8]
