"""Review each accepted card against the original PDF and its attached citations."""
import argparse
import hashlib
import json
from pathlib import Path


def score(reviews):
    claims = sum(r["claims"] for r in reviews)
    citations = sum(r["citations"] for r in reviews)
    return dict(
        reviewed_cards=len(reviews),
        faithfulness=sum(r["supported"] for r in reviews)/claims if claims else None,
        citation_precision=sum(r["correct"] for r in reviews)/citations if citations else None,
    )


def count(prompt, limit):
    while True:
        value = input(f"{prompt} (0–{limit}) ").strip()
        if value.isdecimal() and int(value) <= limit:
            return int(value)


def review(raw):
    runs = json.loads(raw)["indexes"][0].get("generation")
    if not runs:
        raise ValueError("Review requires --live output")
    reviews = []
    for run in runs:
        if "error" in run:
            print("Failed comparison", run["papers"], run["error"])
            continue
        for row in run["report"]["findings"]:
            for item in row["evidence"]:
                paper = run["papers"][item["source"]-1]
                print(paper, row["topic"], item["text"])
                citations = [item] + item["additional"]
                for c in citations:
                    print("Page", c["page"], c["excerpt"])
                claims = count("Distinct factual statements", 100)
                supported = count("Statements entailed by cited evidence", claims)
                correct = count("Citations on the right PDF page supporting the answer", len(citations))
                reviews.append(dict(paper=paper, topic=row["topic"], claims=claims,
                                    supported=supported, correct=correct, citations=len(citations)))
    return dict(run_sha256=hashlib.sha256(raw).hexdigest(), reviews=reviews, **score(reviews))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = review(args.run.read_bytes())
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
    print(score(results["reviews"]))
