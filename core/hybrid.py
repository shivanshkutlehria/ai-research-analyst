"""Paper-local BM25 and structural signals for the four-topic Overview."""
import math
import re
import unicodedata
from collections import Counter

TERMS = {
    "objectives": "objective purpose aim propose introduce investigate explore research question motivation",
    "methods": "methods methodology design training procedure setup data participants evaluation use used",
    "findings": "results findings outperform outperforms improvement accuracy performance observed show demonstrated",
    "limitations": "limitations limitation limited future work cannot constraints drawbacks bias biased underpowered",
}

# Prefer descriptions of the authors' own work over a literature survey.
CUES = {
    "objectives": r"\b(?:we|this (?:paper|study)) (?:explore|investigate|introduce|propose|present|study|examine|aim)s?\b",
    "methods": r"\b(?:we (?:use|train|employ|initialize)|our (?:default|experimental)|hyperparameters|training setup)\b",
    "findings": r"\b(?:we (?:show|find|observe)|outperforms?|state of the art|improves? over)\b",
    "limitations": r"\b(?:we (?:did not find|leave|were unable|could not)|not straightforward|lower performance|limited by|drawbacks? of our)\b",
}


def tokens(text):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())


class LexicalIndex:
    def __init__(self, docs):
        self.rows = [Counter(tokens(c.page_content)) for c in docs]
        self.df = Counter(term for row in self.rows for term in row)
        self.avg = sum(row.total() for row in self.rows) / max(1, len(docs)) or 1

    def scores(self, topic):
        """Normalize within each paper/topic so rare terms cannot swamp vector ranks."""
        terms = TERMS[topic].split()
        weights = {t: math.log((len(self.rows)+1)/(self.df[t]+0.5)) for t in terms}
        scores = []
        for row in self.rows:
            norm = 1.5 * (0.25 + 0.75 * row.total()/self.avg)
            scores.append(sum(weights[t]*2.5*row[t]/(row[t]+norm) for t in terms if row[t]))
        peak = max(scores, default=0) or 1
        return [s/peak for s in scores]


def bonus(doc, topic, lexical):
    text = " ".join(unicodedata.normalize("NFKC", doc.page_content).lower().split())
    cue = re.search(CUES[topic], text)
    section = doc.metadata.get("section")
    value = 3 * lexical
    if cue:
        value += 5
        if topic in ("objectives", "findings") and (section == "abstract" or doc.metadata.get("page") == 1):
            value += 10
        if topic == "methods" and section == "methods":
            value += 3
    if topic == "limitations" and re.search(r"\b(?:our|we)\b", text) and cue:
        value += 8
    return value


def restore_appendix(docs):
    """A bibliography can end before the PDF does. Leave stored metadata intact."""
    appendix = False
    for doc in docs:
        if doc.metadata.get("section") != "references":
            appendix = False
        elif re.match(r"(?i)^\s*append(?:ix|ices)\b", doc.page_content):
            appendix = True
        if appendix:
            doc = doc.model_copy(update={"metadata": {**doc.metadata, "section": "appendix"}})
        yield doc
