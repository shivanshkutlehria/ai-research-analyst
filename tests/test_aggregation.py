import json
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from core.comparison import generate, validated_findings
from core.comparison_limits import ComparisonLimited
from core.qualification import illustrative, notices


def doc(page, text, topic="Methods"):
    return Document(page_content=text, metadata={"page": page, "topics": [topic]})


def draft(entries, topic="Methods", summary=""):
    return json.dumps({"findings": [{"topic": topic, "comparison": summary, "evidence": entries}]})


class AggregationTests(TestCase):
    def setUp(self):
        self.groups = [
            [doc(1, "The study involved 20 students."), doc(2, "Interviews lasted 30 minutes.")],
            [doc(3, "The authors analyzed survey responses.")],
        ]
        self.first = {
            "passage_ids": ["A1", "A2"],
            "text": "20 students took part in 30 minute interviews.",
        }
        self.second = {"passage_ids": ["B1"], "text": "The study used surveys."}

    def test_multi_page_quantities_are_bound_to_one_source(self):
        row = validated_findings(draft([self.first]), self.groups)[0]
        self.assertEqual(row.evidence[0].additional[0].page, 2)
        for ids in (["A1", "B1"], ["A1", "A3"], ["A1"], ["A1", "A1"]):
            self.assertFalse(
                validated_findings(draft([{**self.first, "passage_ids": ids}]), self.groups)
            )

    def test_detailed_answer_survives_but_wrong_numbers_do_not(self):
        entry = {**self.first, "text": "The study used interviews with students. " * 10}
        self.assertTrue(validated_findings(draft([entry]), self.groups))
        entry["text"] += "900 participants."
        self.assertFalse(validated_findings(draft([entry]), self.groups))

    def test_bad_field_diagnostics_do_not_leak_values_or_keys(self):
        stats = Counter()
        validated_findings(
            draft([{"private_field": "secret", "passage_ids": ["BAD"]}]), self.groups, stats
        )
        self.assertEqual(stats["invalid_passage_ids"], 1)
        self.assertNotIn("private", str(stats))
        self.assertNotIn("secret", str(stats))

    @patch("core.agent.get_llm")
    def test_only_repair_failed_source(self, llm):
        model = llm.return_value
        model.invoke.return_value.content = draft([self.first, {"passage_ids": ["B1"]}])
        model.bind.return_value.invoke.return_value.content = draft(
            [{**self.first, "text": "Do not overwrite"}, self.second]
        )
        payload = {"question": "Overview", "passages": [{"passage_id": p} for p in ["A1", "A2", "B1"]]}
        messages = [HumanMessage(content=json.dumps(payload))]
        rows = generate(messages, self.groups, True)
        repaired = model.bind.return_value.invoke.call_args.args[0][-1].content
        self.assertNotIn("A1", repaired)
        self.assertIn("B1", repaired)
        self.assertEqual([e.text for e in rows[1].evidence], [self.first["text"], self.second["text"]])
        self.assertTrue(rows[1].comparison)
        model.bind.return_value.invoke.assert_called_once()
        model.bind.return_value.invoke.side_effect = ComparisonLimited(60)
        self.assertEqual(len(generate(messages, self.groups, True)[1].evidence), 1)

    @patch("core.agent.get_llm")
    def test_wrong_topic_in_secondary_reference_fails(self, llm):
        self.groups[0][1].metadata["topics"] = ["Limitations"]
        llm.return_value.invoke.return_value.content = draft([self.first, self.second])
        self.assertEqual([e.source for e in generate([], self.groups, True)[1].evidence], [2])

    @patch("core.agent.get_llm")
    def test_qualification_is_source_scoped(self, llm):
        self.assertFalse(illustrative("The illustrative diagram describes the model."))
        self.assertFalse(illustrative("These results are not illustrative."))
        warnings = notices([doc(6, "The values reported here are illustrative examples.")])
        llm.return_value.invoke.return_value.content = draft(
            [self.first, self.second], "Results", "A performed better."
        )
        row = generate([], self.groups, False, [warnings, []])[0]
        self.assertEqual(row.evidence[0].additional[-1].role, "qualification")
        self.assertEqual(row.evidence[1].presentation, "answer")
        self.assertNotIn("better", row.comparison)
