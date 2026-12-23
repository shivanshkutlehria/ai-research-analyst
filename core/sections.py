"""Section boundaries and reversible cleanup for page-local PDF text."""

import re
from collections import Counter

from langchain_core.documents import Document

HEADINGS = {
    "abstract": r"abstract|summary",
    "objectives": r"(?:(?:research problem & |research )?objectives?|research questions?|aims?)",
    "methods": r"(?:materials and )?methods?|methodology|experimental (?:setup|design(?: & evaluation)?)|study design|participants|data collection|pilot study|evaluation protocol",
    "findings": r"(?:key )?(?:results|findings)(?: and discussion)?",
    "limitations": r"(?:study )?limitations?(?: and future work)?|threats to validity",
    "other": r"introduction|related work|literature review|discussion(?: and conclusions?)?|conclusions?|future work|keywords|index terms|background",
    "references": r"references|bibliography",
}
HEADER = re.compile(
    r"^[ \t]*(?:(?:[IVX]+|\d+(?:\.\d+)*)\.?[ \t]+)?("
    + "|".join(f"(?P<{name}>{pattern})" for name, pattern in HEADINGS.items())
    + r")[ \t]*(?=$|[—:.-])",
    re.IGNORECASE | re.MULTILINE,
)


def clean_pages(pages):
    """Strip only repeated marginal lines and adjacent running page numbers."""

    def margins(lines):
        return {lines[0].strip(), lines[-1].strip()} if lines else set()

    contents = [p.page_content.splitlines() for p in pages]
    counts = Counter(line for lines in contents for line in margins(lines))
    for page, lines in zip(pages, contents):
        for edge in (0, -1):
            if not lines:
                break
            line = lines[edge].strip()
            if counts[line] >= max(3, len(pages) / 2) and not HEADER.match(line):
                lines.pop(edge)
                while lines and not lines[edge].strip():
                    lines.pop(edge)
                if lines and re.fullmatch(r"\s*\d{1,4}\s*", lines[edge]):
                    lines.pop(edge)
        text = "\n".join(lines).strip()
        if text:
            yield Document(page_content=text, metadata=page.metadata)


def sections(pages):
    section, heading, serial = "unknown", "", 0
    for page in pages:
        text = page.page_content
        start = 0
        for match in [*HEADER.finditer(text), None]:
            part = text[start : match.start() if match else None].strip()
            if part:
                yield Document(
                    page_content=part,
                    metadata={
                        **page.metadata,
                        "section": section,
                        "heading": heading,
                        "section_id": serial,
                        "index_version": 2,
                    },
                )
            if match:
                start = match.start()
                section = next(k for k, v in match.groupdict().items() if v)
                heading = match.group().strip()
                serial += 1
