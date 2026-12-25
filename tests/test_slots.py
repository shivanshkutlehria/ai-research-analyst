import json
from collections import Counter
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from core import slots
from core.comparison import compare, verified_entry
from core.comparison_limits import ComparisonLimited
from core.overview import QUESTION, TOPICS


def doc(name, page=1):
    return Document(page_content=f"The study used interviews with {page} participant.",
                    metadata={"page": page, "topics": list(TOPICS), "paper_id": name})


def result(messages):
    allowed = json.loads(messages[-1].content)["allowed"]
    return {key: {"text": "The study used interviews.", "passage_ids": ids[:1]}
            for key, ids in allowed.items()}


class SlotsTests(TestCase):
    def setUp(self):
        self.ids = ["one", "two", "three", "four"]
        self.enterContext(patch("core.retriever.get_vectorstore"))
        self.enterContext(patch("core.comparison.plan", return_value={
            t: [1.] for t in ("objectives", "methods", "findings", "limitations")}))
        self.enterContext(patch("core.comparison.select", side_effect=lambda s, pid, *a, **kw: [doc(pid)]))
        model = self.enterContext(patch("core.agent.get_llm")).return_value
        model.model_name = "openai/gpt-oss-120b"
        self.invoke = model.bind.return_value.invoke

    def test_recovery_isolated_even_when_twelve_slots_are_missing(self):
        def respond(messages):
            answers = result(messages)
            if self.invoke.call_count < 3:
                answers = {k: v for k, v in answers.items() if k.startswith("A_")}
            else:
                self.assertEqual(len(answers), 12)
                self.assertFalse(any(k.startswith("A_") for k in answers))
                answers["A_methods"] = {"text": "Overwrite", "passage_ids": ["A1"]}
            return AIMessage(content=json.dumps(answers))

        self.invoke.side_effect = respond
        with self.assertLogs("core.comparison", "INFO") as logs:
            report = compare(QUESTION, self.ids, "trace123")
        self.assertIn("request_id=trace123", str(logs.output))
        self.assertNotIn("used interviews", str(logs.output))
        self.assertFalse(report.incomplete)
        self.assertEqual(self.invoke.call_count, 3)
        for row in report.findings:
            self.assertEqual([e.source for e in row.evidence], [1, 2, 3, 4])
            self.assertNotIn("Overwrite", row.comparison)

    def test_explicit_abstention_requires_new_evidence(self):
        def respond(messages):
            answers = result(messages)
            if self.invoke.call_count == 1:
                answers["B_methods"] = {"text": "", "passage_ids": []}
            return AIMessage(content=json.dumps(answers))

        self.invoke.side_effect = respond
        with patch("core.slots.select", return_value=[doc("two")]):
            partial = compare(QUESTION, self.ids)
        self.assertTrue(partial.incomplete)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual([c.source for c in partial.candidates], [2])
        self.invoke.reset_mock()
        with patch("core.slots.select", return_value=[doc("two", 7)]):
            complete = compare(QUESTION, self.ids)
        self.assertFalse(complete.incomplete)
        self.assertEqual(complete.findings[1].evidence[1].page, 7)
        self.assertEqual(complete.sources[1].pages_searched, [1, 7])

    def test_rate_limit_does_not_erase_first_pair(self):
        def respond(messages):
            if self.invoke.call_count > 1:
                raise ComparisonLimited(60)
            return AIMessage(content=json.dumps(result(messages)))

        self.invoke.side_effect = respond
        partial = compare(QUESTION, self.ids)
        self.assertTrue(partial.incomplete)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual(len(partial.candidates), 8)
        for row in partial.findings:
            self.assertEqual([c.source for c in row.evidence], [1, 2])

    def test_slot_rejects_wrong_source_topic_and_quantity(self):
        groups = [[doc(i), doc(i, 2)] for i in self.ids]
        for bad in (["B1"], ["A2"], ["A1", "B1"], ["A1"]):
            data = {"A_methods": {"passage_ids": bad, "text": "20 participants."}}
            stats = Counter()
            answer, _ = slots.decode(json.dumps(data), {"A_methods": (1, "Methods", ["A1"])},
                                     groups, stats, verified_entry)
            self.assertFalse(answer)
            self.assertEqual(stats["unsupported_number" if bad == ["A1"] else "invalid_passage"], 1)

    def test_bad_second_batch_and_failed_repair_keep_valid_first_pair(self):
        def respond(messages):
            if self.invoke.call_count > 1:
                return AIMessage(content='{"unexpected_private_field": []}')
            return AIMessage(content=json.dumps(result(messages)))
        self.invoke.side_effect = respond
        with self.assertLogs("core.comparison", "INFO") as logs:
            report = compare(QUESTION, self.ids[:3])
        self.assertEqual(self.invoke.call_count, 3)
        self.assertNotIn("unexpected_private_field", str(logs.output))
        self.assertEqual(sum(len(row.evidence) for row in report.findings), 8)
        self.assertTrue(report.incomplete)

    def test_synthesis_sees_only_verified_claims_and_bad_summary_falls_back(self):
        def respond(messages):
            payload = json.loads(messages[-1].content)
            if "rows" in payload:
                self.assertNotIn("passages", payload)
                self.assertEqual(set(payload["rows"]["row_0"]["claims"]), set("ABCD"))
                content = {"row_0": "[A], [B], [C] and [D] used interviews.",
                           "row_1": "[A], [B], [C] and [D] interviewed 55 students.",
                           "row_2": "[A] alone supports this."}
            else:
                content = result(messages)
            return AIMessage(content=json.dumps(content))

        self.invoke.side_effect = respond
        report = compare(QUESTION, self.ids)
        self.assertEqual(self.invoke.call_count, 3)
        self.assertIn("[D]", report.findings[0].comparison)
        self.assertNotIn("55", report.findings[1].comparison)
        self.assertNotIn("alone", report.findings[2].comparison)
        self.assertTrue(all(row.comparison for row in report.findings))

    def test_no_summary_failure_can_erase_accepted_claims(self):
        def respond(messages):
            if self.invoke.call_count == 3:
                raise ComparisonLimited(60)
            return AIMessage(content=json.dumps(result(messages)))
        self.invoke.side_effect = respond
        report = compare(QUESTION, self.ids)
        self.assertFalse(report.incomplete)
        self.assertEqual([len(row.evidence) for row in report.findings], [4]*4)
        self.assertTrue(all(row.comparison for row in report.findings))
