"""Query planning and paper-scoped hybrid retrieval shared by analysis and comparison."""

import re

from langchain_core.documents import Document

from core.overview import TOPICS, is_overview
from core.sections import clean_pages, sections

# Route by intent, rank by what a passage actually says, not just the heading.
INTENTS = {
    "abstract": r"abstract",
    "objectives": r"objectives?|aims?|purpose|research questions?|goals?",
    "methods": r"methods?|methodology|study designs?|datasets?|sample sizes?|participants?|experimental setup|interviewed",
    "findings": r"findings?|results?|outcomes?",
    "limitations": r"limitations?|weaknesses|threats to validity|shortcomings",
}
QUERIES = {
    "objectives": "What is the authors' own research question, objective or proposed contribution?",
    "methods": "How was the study conducted? Design, procedure, sample and data collection.",
    "findings": "What results were reported? Distinguish measured outcomes from illustrative values.",
    "limitations": "Which study limitations and threats to validity do the authors acknowledge?",
}
SIGNALS = {
    "objectives": r"this (?:paper|study) (?:proposes|aims|investigates|presents)|we (?:propose|aim)|purpose of (?:this|the) study|posed in this study|research question.{0,140}\?",
    "methods": r"data were collected|participants were|randomly assigned|operationalizes|procedure consisted|we (?:conducted|recruited|used)|experimental protocol",
    "findings": r"results (?:show|demonstrat|indicat)|we found|illustrative|placeholders?|most (?:often|frequently)|significant (?:increase|decrease|difference)|analysis (?:showed|revealed)",
    "limitations": r"limitations? of (?:the|this) study|underpowered|small (?:sample|number of participants)|limited by|limits? (?:the )?generali|anticipated limitations|has some limitations",
}
LABELS = dict(zip(QUERIES, TOPICS))
FACT = re.compile(r"\b(how many|sample size|number of|which dataset|what dataset)\b", re.IGNORECASE)


def intents(question):
    if is_overview(question):
        return list(QUERIES)
    return [k for k, v in INTENTS.items() if re.search(rf"\b(?:{v})\b", question, re.IGNORECASE)]


def plan(store, question):
    keys = intents(question) or ["general"]
    if len(keys) == 1:
        return {keys[0]: store.embeddings.embed_query(question)}
    queries = [
        QUERIES.get(k, "Abstract") + ("" if is_overview(question) else " " + question) for k in keys
    ]
    # The store is configured for RETRIEVAL_QUERY. Batch once, reuse across papers.
    vectors = store.embeddings.embed_documents(queries)
    return dict(zip(keys, vectors, strict=True))


def eligible(c, pid):
    page = c.metadata.get("page")
    return (
        c.metadata.get("paper_id") == pid
        and type(page) is int
        and page > 0
        and bool(c.page_content.strip())
    )


def catalog(store, pid):
    data = store.get(where={"paper_id": pid}, include=["documents", "metadatas"])
    rows = []
    for i, (text, meta) in enumerate(zip(data["documents"], data["metadatas"])):
        if not text or not meta:
            continue
        doc = Document(page_content=text, metadata=meta)
        if eligible(doc, pid):
            suffix = data["ids"][i].rsplit(":", 1)[-1] if data.get("ids") else ""
            rows.append((int(suffix) if suffix.isdigit() else i, doc))
    ordered = [c for _, c in sorted(rows, key=lambda pair: pair[0])]
    if all(c.metadata.get("index_version") == 2 for c in ordered):
        return ordered
    # Infer sections in memory for v1, preserving exact substrings and PDF pages.
    first = {}
    for c in ordered:
        first.setdefault(c.metadata["page"], c)
    cleaned = {c.metadata["page"]: c for c in clean_pages(list(first.values()))}
    return list(
        sections(
            cleaned.get(c.metadata["page"], c) if c is first[c.metadata["page"]] else c for c in ordered
        )
    )


def key(c):
    return c.metadata["page"], c.page_content.strip()


def rank(c, topic, semantic, question):
    section = c.metadata.get("section")
    text = " ".join(c.page_content.split()).lower()
    score = semantic
    if topic == "general":
        return score
    if section == topic:
        score += 5
        if c.metadata.get("heading") and c.page_content.startswith(c.metadata["heading"]):
            score += 2
    elif section == "abstract" and topic != "limitations":
        score += 2
    if topic in SIGNALS and re.search(SIGNALS[topic], text):
        score += 7
    if topic == "methods" and re.search(
        r"data (?:were|was) collected|we (?:surveyed|interviewed)", text
    ):
        score += 8
    if topic == "methods" and re.search(r"limitations?|may have yielded|underpowered", text):
        score -= 6
    if topic == "objectives" and "?" in text and section == topic:
        score += 3
    if topic == "findings" and "illustrative" in text and section == topic:
        score += 4
    if FACT.search(question) and re.search(r"\b\d+ (?:participants|patients|students|subjects)", text):
        score += 5
    if is_overview(question):
        return score
    terms = set(re.findall(r"[a-z]{5,}", question.lower())) - {
        "which",
        "these",
        "compare",
        "papers",
        "their",
        "study",
    }
    return score + min(3, len(terms.intersection(text.split())))


def select(store, pid, vectors, question, limit=8, *, qualifications=None, hybrid=True, rerank=None):
    docs = catalog(store, pid) if "general" not in vectors else []
    if qualifications is not None and "findings" in vectors:
        from core.qualification import notices
        qualifications.extend(notices(docs))
    use_hybrid = hybrid and is_overview(question)
    if use_hybrid:
        from core.hybrid import LexicalIndex, bonus, restore_appendix
        docs = list(restore_appendix(docs))

    lexical = None
    buckets = []
    for topic, vector in vectors.items():
        hits = store.similarity_search_by_vector(vector, k=8, filter={"paper_id": pid})
        hits = [c for c in hits if eligible(c, pid)]
        ranks = {key(c): 4 - i * 0.4 for i, c in enumerate(hits[:8])}
        pool = docs or hits
        pool = [
            c
            for c in pool
            if c.metadata.get("section") != "references" and 10 <= len(c.page_content.strip()) <= 800
        ]
        # Keep broad semantic hits as a fallback when no targeted section exists.
        if topic == "limitations" and not use_hybrid:
            focused = [
                c
                for c in pool
                if c.metadata.get("section") == topic
                or re.search(
                    r"\blimitations?\b|underpowered|generali[sz]ability", c.page_content, re.IGNORECASE
                )
            ]
            pool = focused or pool
        if topic == "abstract" and any(c.metadata.get("section") == topic for c in pool):
            first = next(c.metadata["section_id"] for c in pool if c.metadata["section"] == topic)
            picks = [c for c in pool if c.metadata["section_id"] == first]
        else:
            scores = [(rank(c, topic, ranks.get(key(c), 0), question), i) for i, c in enumerate(pool)]
            if use_hybrid:
                if lexical is None or not docs:
                    lexical = LexicalIndex(pool)
                weights = lexical.scores(topic)
                scores = [(score + bonus(pool[i], topic, weights[i]), i) for score, i in scores]
            ranked = sorted(scores, key=lambda pair: -pair[0])
            if use_hybrid and rerank and ranked:
                head = ranked[:4]
                logits = rerank(QUERIES[topic], [pool[i].page_content for _, i in head])
                ranked = sorted(
                    [(s + logit, i) for (s, i), logit in zip(head, logits, strict=True)],
                    key=lambda pair: -pair[0],
                )
            picks = []
            cap = 2 if len(vectors) > 1 else 4
            for score, i in ranked:
                if score <= 0 or (picks and score < ranked[0][0] * 0.55):
                    break
                c = pool[i]
                if any(key(p) == key(c) for p in picks):
                    continue
                picks.append(c)
                if (
                    FACT.search(question)
                    and len(vectors) == 1
                    and score >= 10
                    and re.search(
                        r"\b\d+ (participants|patients|students|subjects)\b",
                        " ".join(c.page_content.split()),
                        re.IGNORECASE,
                    )
                ):
                    break
                if len(picks) >= cap:
                    break
                # Expand an unfinished passage only inside its own section.
                if (
                    topic != "general"
                    and i + 1 < len(pool)
                    and c.metadata.get("section_id") is not None
                    and c.metadata["section_id"] == pool[i + 1].metadata.get("section_id")
                    and not c.page_content.rstrip().endswith((".", "?", "!"))
                    and len(vectors) == 1
                    and len(picks) == 1
                ):
                    picks.append(pool[i + 1])
        buckets.append((LABELS.get(topic, topic.title()), picks))
    # Round robin ensures each requested topic has a chance before any second hit.
    selected = {}
    for n in range(limit):
        for label, picks in buckets:
            if n >= len(picks):
                continue
            c = picks[n]
            if key(c) not in selected and len(selected) < limit:
                selected[key(c)] = Document(
                    page_content=c.page_content, metadata={**c.metadata, "topics": []}
                )
            if key(c) in selected:
                selected[key(c)].metadata["topics"].append(label)
    return list(selected.values())
