"""Estimate marginal live-run cost using the user's actual provider rates."""
import argparse
import json
from pathlib import Path


def estimate(rows, input_rate, output_rate, embedding_cost):
    usage = [u for row in rows for u in row["usage"]]
    if any(not u or "input_tokens" not in u or "output_tokens" not in u for u in usage):
        raise ValueError("Incomplete token accounting. Check provider logs.")
    return embedding_cost + sum(u["input_tokens"] * input_rate + u["output_tokens"] * output_rate
                                for u in usage) / 1_000_000


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("input-rate", "output-rate", "embedding-cost"):
        parser.add_argument("--" + name, type=float, required=True)
    args = parser.parse_args()
    rows = json.loads(Path("data/eval/live.json").read_text())
    print("Estimated USD", estimate(rows, **vars(args)))
