import json
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from core.comparison import compare, verified_entry
from core.comparison_limits import ComparisonLimited
from core.overview import QUESTION, TOPICS
from core.quantities import supported
from core.slots import decode


def passage(text, page, topic="Methods"):
    return Document(page_content=text, metadata={"page": page, "topics": [topic]})


class NumericTests(TestCase):
    def test_exact_equivalents(self):
        for text, source in [
            ("3 open domain QA tasks", "three open domain QA tasks"),
            ("100,000 steps", "100K steps"),
            ("1,500,000 parameters", "1.5 million parameters"),
            ("1.5M parameters", "1,500,000 parameters"),
            ("−2.50 minutes", "-2.5 minutes"),
            ("20 students", "twenty students"),
            ("86% accuracy", "Accuracy 0.86 Precision 0.85 Recall 0.83"),
            ("Precision was .85", "Accuracy 0.86 Precision 85 percent"),
        ]:
            with self.subTest(text=text):
                self.assertTrue(supported(text, [source]))

    def test_unsafe_matches(self):
        for text, source in [
            ("3 tasks", "13 tasks"),
            ("100 steps", "100K steps"),
            ("25 students", "20 students"),
            ("100 participants", "100 epochs"),
            ("20 students", "20 minutes and 30 students"),
            ("86% accuracy", "Accuracy 0.81 Precision 0.86"),
            ("86% accuracy", "Recall 0.86"),
            ("86% accuracy", "Accuracy 86"),
            ("86% accuracy", "Accuracy 0.86 minutes"),
            ("3 groups", "3 experiments"),
            ("86%", "0.86"),
            ("0.86 minutes", "86% accuracy"),
            ("86 percentage points", "86%"),
            ("-2.5 minutes", "2.5 minutes"),
            ("5 participants", "T5 participants"),
            ("5", "T5"),
            ("GPT4", "T4"),
            ("twenty tasks", "ten tasks"),
            ("100,001 steps", "100K steps"),
        ]:
            with self.subTest(text=text):
                self.assertFalse(supported(text, [source]))

    def test_cannot_stitch_value_to_unit_across_passages(self):
        self.assertFalse(supported("20 participants", ["The total was 20", "participants."]))
        self.assertTrue(supported("20 students, 30 minutes", ["20 students", "30 minutes"]))

    def test_rebind_requires_exact_context_and_scoped_ids(self):
        original = passage("The study used interviews.", 1)
        target = passage("We interviewed twenty students.", 2)
        item = {"text": "We interviewed 20 students.", "passage_ids": ["A1"]}
        stats = Counter()
        key = "A_methods"
        for group, ids, ok in [
            ([original, target], ["A1", "A2"], True),
            ([original, target], ["A1"], False),
            ([original, passage("We did not interview 20 students.", 2)], ["A1", "A2"], False),
            ([original, passage("We interviewed 22 students.", 2)], ["A1", "A2"], False),
            ([original], ["A1"], False),
        ]:
            accepted, _ = decode(json.dumps({key: item}), {key: (1, "Methods", ids)},
                                 [group, [target]], stats, verified_entry)
            self.assertEqual(bool(accepted), ok)
            if ok:
                self.assertEqual(accepted[key].page, 2)
                self.assertEqual(accepted[key].excerpt, target.page_content)
        self.assertEqual(stats["rebound_citation"], 1)

    def test_rate_limited_repair_preserves_actual_cited_suggestion(self):
        docs = [passage("The unrelated methods passage.", 1),
                passage("The interviews took place with 20 students.", 9)]
        for d in docs:
            d.metadata["topics"] = list(TOPICS)
        self.enterContext(patch("core.retriever.get_vectorstore"))
        self.enterContext(patch("core.comparison.plan", return_value={"methods": [1.]}))
        self.enterContext(patch("core.comparison.select", return_value=docs))
        lookup = self.enterContext(patch("core.slots.select", return_value=[passage("Another method.", 4)]))
        model = self.enterContext(patch("core.agent.get_llm")).return_value
        invoke = model.bind.return_value.invoke

        def respond(messages):
            data = json.loads(messages[-1].content)
            if invoke.call_count == 3:
                self.assertEqual(set(data["allowed"]), {"C_methods"})
                self.assertIn("20 students", data["passages"]["C1"])
                self.assertIn("Another method", data["passages"]["C2"])
                raise ComparisonLimited(90)
            return AIMessage(content=json.dumps({
                key: {"passage_ids": [ids[-1]], "text": "25 students" if key == "C_methods" else "Interviews"}
                for key, ids in data["allowed"].items()
            }))

        invoke.side_effect = respond
        with self.assertLogs("core.comparison", "INFO") as logs:
            report = compare(QUESTION, ["one", "two", "three", "four"])
        self.assertEqual(invoke.call_count, 3)
        self.assertEqual(lookup.call_args.args[1], "three")
        self.assertEqual(sum(len(r.evidence) for r in report.findings), 15)
        self.assertTrue(report.incomplete)
        candidate, = report.candidates
        self.assertEqual((candidate.source, candidate.page, candidate.topic), (3, 9, "Methods"))
        self.assertTrue(candidate.numeric_rejection)
        self.assertNotIn("25 students", report.model_dump_json())
        self.assertNotIn("students", str(logs.output))
        self.assertIn("numeric_suggestions", str(logs.output))
