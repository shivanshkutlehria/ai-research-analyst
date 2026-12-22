"""Record human judgements against a specific live run."""
import hashlib
import json
from pathlib import Path

from evaluation.run import CASES


def summarize(reviews):
    def ratio(a, b):
        total = sum(r[b] for r in reviews)
        return sum(r[a] for r in reviews) / total if total else None

    return {"faithfulness": ratio("supported", "claims"),
            "citation_precision": ratio("correct", "citations"),
            "citation_coverage": ratio("cited_claims", "claims"),
            "answer_accuracy": ratio("accurate", "answerable"),
            "abstention_accuracy": ratio("abstained", "absent")}


def count(label, maximum):
    while True:
        value = input(f"{label} (0–{maximum}) ").strip()
        if value.isdecimal() and int(value) <= maximum:
            return int(value)


def main():
    root = Path("data/eval")
    raw = (root / "live.json").read_bytes()
    rows = json.loads(raw)
    if [r["case"] for r in rows] != [c[0] for c in CASES]:
        raise ValueError("Expected one complete live run in case order")
    path = root / ("review-" + hashlib.sha256(raw).hexdigest()[:16] + ".json")
    reviews = json.loads(path.read_text()) if path.exists() else []
    for case, row in list(zip(CASES, rows))[len(reviews):]:
        print(case)
        for page, text in zip(row["pages"], row["passages"]):
            print(f"Page {page}", text)
        print(row["answer"])
        answerable = int(bool(case[3]))
        claims = count("Factual claims", 1000)
        supported = count("Claims supported by retrieved text", claims)
        citations = count("Claim and page citation pairs", 1000)
        correct = count("Pairs supported on that page", citations)
        cited = count("Distinct claims with a correct citation", min(correct, supported))
        reviews.append(dict(case=case[0], claims=claims, supported=supported,
                            citations=citations, correct=correct, cited_claims=cited,
                            answerable=answerable, absent=1-answerable,
                            accurate=count("Correct answer?", 1) if answerable else 0,
                            abstained=0 if answerable else count("Correct abstention?", 1)))
        path.write_text(json.dumps(reviews, indent=2))
    print(json.dumps(summarize(reviews), indent=2))


if __name__ == "__main__":
    main()
