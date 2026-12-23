"""Conservative scope checks for explicitly illustrative results."""

import re

# Require language about the evidence, rather than e.g. "illustrative diagram".
_NOTICE = re.compile(
    r"\b(?:results|figures|values|scores|metrics|numbers|outcomes)\b[^.!?]{0,85}"
    r"\b(?:are|were|remain|as)\s+(?:only |purely |merely )?(?:illustrative|placeholders?)\b"
    r"|\billustrative (?:results|values|placeholders?|figures|scores)\b"
    r"|\bplaceholders? pending\b|\bpending (?:pilot )?data collection\b"
    r"|\bsample data\s+(?:metric|accuracy|precision|score)\b",
    re.IGNORECASE,
)


def illustrative(text):
    return bool(_NOTICE.search(" ".join(text.split())))


def notices(docs):
    """At most two distinct pages, prioritizing explicit limitations over table labels."""
    found = {}
    for c in docs:
        if c.metadata.get("section") == "references" or not 10 <= len(c.page_content) <= 800:
            continue
        if illustrative(c.page_content):
            text = " ".join(c.page_content.split())
            page = c.metadata["page"]
            weight = 2 if re.search(r"no substantive|pending|placeholders?", text, re.IGNORECASE) else 1
            if re.search(
                r"values reported|no substantive empirical|results presented", text, re.IGNORECASE
            ):
                weight = 3
            elif "sample data" in c.page_content.lower():
                weight = 0
            if page not in found or weight > found[page][0]:
                found[page] = weight, c
    return [c for _, c in sorted(found.values(), key=lambda x: -x[0])[:2]]
