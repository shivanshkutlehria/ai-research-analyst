import json
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from evaluation.overview import TOPICS, assess, latency, live_report, summary
from evaluation.overview_review import score


class OverviewMetrics(unittest.TestCase):
    def test_wrong_topic_wrong_page_and_missed_target(self):
        chunks = [
            Document(page_content="find", metadata={"page": 2, "topics": [TOPICS[0]]}),
            Document(page_content="ﬁnd", metadata={"page": 1, "topics": [TOPICS[0]]}),
        ]
        rows = assess(chunks, [(1, "find"), (1, "find"), (3, "find"), (1, "no")])
        result = summary(rows)
        self.assertEqual(result["anywhere"], 2)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["recall"], .25)
        self.assertEqual(result["mrr"], .125)
        self.assertEqual(summary(assess(chunks, [(1, "find")]*4, False))["hits"], 4)

    def test_empty_and_timing(self):
        self.assertIsNone(summary(assess([], [(1, "x")]*4))["precision"])
        self.assertIsNone(score([])["faithfulness"])
        self.assertEqual(latency(range(1, 21)), dict(n=20, median_ms=10.5, p95_ms=19))

    def test_review_is_weighted_by_statement_and_citation(self):
        result = score([dict(claims=2, supported=1, correct=1, citations=1),
                        dict(claims=1, supported=0, correct=1, citations=3)])
        self.assertEqual(result["faithfulness"], 1/3)
        self.assertEqual(result["citation_precision"], .5)

    @patch("core.agent.get_llm")
    @patch("core.comparison.select")
    @patch("core.comparison.plan")
    def test_graph_capture(self, plan, select, llm):
        select.return_value = [Document(page_content="Participants were interviewed.",
                                        metadata={"page": 1, "topics": ["Methods"]})]
        response = llm.return_value.invoke.return_value
        response.content = json.dumps({"findings": [{"topic": "Methods", "comparison": "",
            "evidence": [{"source": 1, "passage_ids": ["A1"], "text": "Interviews were used."}]}]})
        response.usage_metadata = dict(input_tokens=123, output_tokens=12)
        run = live_report(Mock(), ("sample", "ieee"))
        self.assertEqual(run["accepted"], 1)
        self.assertEqual(run["usage"]["input_tokens"], 123)
        self.assertEqual(run["report"]["findings"][1]["evidence"][0]["page"], 1)
