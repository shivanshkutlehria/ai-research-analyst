"""Conservative comparison checks for common quantities in English research papers.

Each value needs a witness in one passage. This checks numeric consistency, not entailment.
"""
import re
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext

COUNTS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split(), range(21), strict=True))
SCALE = {"K": 3, "k": 3, "M": 6, "B": 9, "thousand": 3, "million": 6, "billion": 9}
UNITS = re.compile(
    r"[\s-]*(?:(?:open[- ]domain|qa|training|additional|input|output|trainable|model|"
    r"research|english|college|university|graduate|undergraduate|distinct|different)\s+)*"
    r"(students?|participants?|subjects?|patients?|respondents?|learners?|teachers?|"
    r"experiments?|observations?|classes?|groups?|languages?|words?|items?|pairs?|"
    r"tasks?|datasets?|samples?|examples?|documents?|papers?|models?|questions?|"
    r"steps?|epochs?|tokens?|parameters?|layers?|iterations?|trials?|interviews?|"
    r"minutes?|seconds?|hours?|days?|months?|years?|ms|kg|mg|km|cm|mm|gb|mb|hz)\b", re.I)
# Direction matters. A student cohort can be described as participants,
# but the word "participants" alone cannot establish that they are students.
POPULATIONS = {"student", "participant", "subject", "patient", "respondent", "learner", "teacher"}
SAMPLE_SIZE = re.compile(r"\b(?:sample size|cohort size|number of participants)\s*(?:of|was|is|=|:)?\s*$", re.I)
METRIC = r"(accuracy|precision|recall|f1(?:[ -]score)?|auc)"
BEFORE = re.compile(r"\b" + METRIC + r"\s*(?:of|was|is|at|reached|=|:)?\s*$", re.I)
AFTER = re.compile(r"^\s*" + METRIC + r"\b", re.I)
TOKEN = re.compile(
    r"(?P<identifier>[a-zA-Z]+\d+\w*)|"
    r"(?P<value>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+|"
    r"(?i:\b(?:" + "|".join(COUNTS) + r")\b))"
    r"(?P<scale>[KkMB]\b|\s+(?i:thousand|million|billion)\b)?"
    r"(?P<percent>\s*(?:%|(?i:percent(?:age)?(?:\s+points?)?)\b))?"
)


@dataclass(frozen=True)
class Quantity:
    value: Decimal | str
    unit: str
    metric: str
    kind: str


def facts(text):
    text = " ".join(text.replace("−", "-").split())
    for match in TOKEN.finditer(text):
        if ident := match["identifier"]:
            yield Quantity(ident.casefold(), "", "", "identifier")
            continue
        raw = match["value"].lower()
        after = text[match.end():]
        unit = UNITS.match(after)
        unit = unit[1].lower() if unit else ""
        if unit != "ms":
            unit = unit.removesuffix("s")
        scale = (match["scale"] or "").strip()
        percent = (match["percent"] or "").lower()
        if not unit and not percent and SAMPLE_SIZE.search(text[:match.start()]):
            unit = "participant"
        if raw in COUNTS and not (unit or scale or percent):
            # Ignore idioms such as "one of the authors".
            continue
        metric = BEFORE.search(text[:match.start()]) or AFTER.match(after)
        metric = metric[1].lower().split()[0].split("-")[0] if metric else ""
        with localcontext() as context:
            context.prec = len(raw) + 12
            value = Decimal(COUNTS[raw]) if raw in COUNTS else Decimal(raw.replace(",", ""))
            value = value.scaleb(SCALE.get(scale, SCALE.get(scale.lower(), 0)))
            kind = "number"
            if "point" in percent:
                kind = "points"
            elif percent:
                kind = "percent"
            if metric and not unit and kind != "points":
                if kind == "percent" and 0 <= value <= 100:
                    value, kind = value.scaleb(-2), "ratio"
                elif kind == "number" and 0 <= value <= 1:
                    kind = "ratio"
            yield Quantity(value, unit, metric, kind)


def supported(text, excerpts):
    needed = set(facts(text))
    if not needed:
        return True
    for excerpt in excerpts:
        for fact in facts(excerpt):
            needed.discard(fact)
            if fact.kind == "number" and fact.unit in POPULATIONS:
                needed.discard(replace(fact, unit="participant"))
        if not needed:
            return True
    return False


def replacement(text, passages):
    """Only rebind to a complete matching sentence, with all facts and context intact."""
    ordered = list(facts(text))
    if not any(q.unit or q.metric for q in ordered):
        return None

    def frame(sentence):
        # Preserve every surrounding word (including negation and qualifiers).
        return TOKEN.sub("#", " ".join(sentence.split()).replace("−", "-")).casefold().strip(" .!?")

    target = frame(text)
    for doc in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", doc.page_content.strip()):
            if frame(sentence) == target and list(facts(sentence)) == ordered:
                return doc
    return None
