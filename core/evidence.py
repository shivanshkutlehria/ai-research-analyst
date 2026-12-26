"""Only publish claims with a verbatim span in the current retrieval."""
import re
import unicodedata
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.quantities import supported

ABSTAIN = "I couldn't find enough evidence in the retrieved passages to answer this question."


NON_ANSWER = re.compile(
    r"^(?:(?:one |a )?(?:supported )?(?:finding|fact|answer|claim) in (?:your|my) own words|"
    r"n/?a|unknown|not (?:reported|specified|provided|available|mentioned)|"
    r"(?:no|insufficient) (?:relevant |direct |verified )?(?:information|evidence|data|answer)"
    r"(?: (?:available|provided|found))?)[.! ]*$", re.I)


def unrelated(question, answer, citations):
    """Guard against a real but unrelated quote for a specific free-form question."""
    def words(text):
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return {word.removesuffix("s") for word in re.findall(r"[^\W\d_]{4,}", normalized)}

    # Avoid forcing lexical overlap for broad prompts, short queries or named presets.
    if not re.match(r"(?i)^\s*(?:what|which)\s+(?:was|were|is|are)\b", question):
        return False
    terms = words(question) - set("what which when where were have their with from this that these those "
                                "author paper study research report about each both".split())
    if len(terms) < 3:
        return False
    evidence = set().union(*(words(excerpt) for excerpt in citations))
    anchors = terms & evidence
    return len(anchors) < 2 and not anchors.intersection(words(answer))


class Claim(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=700)
    page: int = Field(gt=0)
    excerpt: str = Field(min_length=10, max_length=800)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[object] = Field(max_length=8)


def numbers(text):
    # Conservative check for copied quantities. Derived values need separate verification.
    return set(re.findall(r"(?<!\d)[−-]?\d+(?:[.,]\d+)*(?:\s*%)?", text.replace(" %", "%").replace("−", "-")))


def validated_claims(content, chunks, stats=None, *, question=''):
    """Resolve one claim at a time. A single malformed field cannot erase its siblings."""
    stats = Counter() if stats is None else stats
    if not isinstance(content, str) or len(content) > 20000:
        stats["invalid_content"] += 1
        return []
    try:
        draft = Draft.model_validate_json(content)
    except ValidationError:
        stats["invalid_draft"] += 1
        return []
    if not draft.claims:
        stats["abstained"] += 1
    by_id = {f"P{i+1}": doc for i, doc in enumerate(chunks)}
    accepted = []
    for raw in draft.claims:
        try:
            if isinstance(raw, dict) and "passage_id" in raw:
                pid = raw["passage_id"]
                if set(raw) != {"text", "passage_id"} or not isinstance(pid, str) or pid not in by_id:
                    stats["invalid_passage"] += 1
                    continue
                doc = by_id[pid]
                claim = Claim(text=raw["text"], page=doc.metadata.get("page"), excerpt=doc.page_content)
            else:
                # Compatibility with older JSON-mode models: require their exact span.
                claim = Claim.model_validate(raw)
                span = original_span(claim, chunks)
                if not span:
                    stats["unmatched_excerpt"] += 1
                    continue
                claim = claim.model_copy(update={"excerpt": span})
        except ValidationError:
            stats["invalid_claim"] += 1
            continue
        if NON_ANSWER.fullmatch(claim.text):
            stats["abstained"] += 1
            continue
        if unrelated(question, claim.text, [claim.excerpt]):
            stats["unrelated"] += 1
            continue
        if re.search(r'(?i)\b(?:pages?|pp?\.)\s*\d|\[\d', claim.text):
            stats["generated_citation"] += 1
            continue
        if not supported(claim.text, [claim.excerpt]):
            stats["unsupported_number"] += 1
            continue
        if claim not in accepted:
            accepted.append(claim)
    return accepted


def original_span(claim, chunks):
    pattern = r'\s+'.join(map(re.escape, claim.excerpt.split()))
    if claim.excerpt[0].isalnum():
        pattern = r"(?<!\w)" + pattern
    if claim.excerpt[-1].isalnum():
        pattern += r"(?!\w)"
    for chunk in chunks:
        page = chunk.metadata.get("page")
        if type(page) is int and page == claim.page:
            match = re.search(pattern, chunk.page_content)
            if match:
                return match.group()
    return None
