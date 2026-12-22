"""Only publish claims with a verbatim span in the current retrieval."""
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ABSTAIN = "I couldn't find enough evidence in the retrieved passages to answer this question."


class Claim(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=700)
    page: int = Field(gt=0)
    excerpt: str = Field(min_length=10, max_length=800)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim] = Field(max_length=8)


def numbers(text):
    # Conservative check for copied quantities. Derived values need separate verification.
    return set(re.findall(r"(?<!\d)[−-]?\d+(?:[.,]\d+)*(?:\s*%)?", text.replace(" %", "%").replace("−", "-")))


def validated_claims(content, chunks):
    if not isinstance(content, str) or len(content) > 20000:
        return []
    try:
        draft = Draft.model_validate_json(content)
    except ValidationError:
        return []
    return match_claims(draft.claims, chunks)


def match_claims(claims, chunks):
    """Return source-exact excerpts only when every supplied claim matches."""
    accepted = []
    for claim in claims:
        if re.search(r'(?i)\b(?:pages?|pp?\.)\s*\d|\[\d', claim.text):
            return []
        if not numbers(claim.text).issubset(numbers(claim.excerpt)):
            return []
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
                    accepted.append(claim.model_copy(update={"excerpt": match.group()}))
                    break
        else:
            return []
    return accepted
