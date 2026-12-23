"""Canonical comparison preset and output topics."""
QUESTION = "Compare the objectives, methods, key findings and limitations of these papers."
TOPICS = ("Objectives", "Methods", "Key findings", "Limitations")


def is_overview(question):
    return " ".join(question.split()).casefold().rstrip(".?") == QUESTION.casefold().rstrip(".")
