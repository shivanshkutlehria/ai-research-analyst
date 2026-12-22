from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.run import bm25, metrics, live_query
from evaluation.review import summarize


def chunk(text, page):
    return SimpleNamespace(page_content=text, metadata={"page": page})


class EvaluationTests(unittest.TestCase):
    def test_scoring_distinguishes_page_and_evidence(self):
        hits = [chunk("other", 8), chunk("8 P100 GPUs", 2), chunk("8 P100 GPUs", 8)]
        self.assertEqual(metrics(hits[:2], [8], "8 P100 GPUs"),
                         dict(page_hit=1, hit=0, reciprocal_rank=0))
        self.assertEqual(metrics(hits, [8], "eight GPUs|8 P100 GPUs")["reciprocal_rank"], 1/3)
        self.assertEqual(metrics(hits, [], None), {})

    def test_ranking_and_review(self):
        docs = [chunk("attention", 1), chunk("bert", 2)]
        self.assertIs(bm25(docs)("BERT")[0], docs[1])
        scores = summarize([dict(claims=2, supported=1, citations=0, correct=0,
                                 cited_claims=0, accurate=0, answerable=1, absent=0, abstained=0)])
        self.assertIsNone(scores["citation_precision"])
        self.assertEqual(scores["faithfulness"], .5)
        self.assertEqual(scores["citation_coverage"], 0)

    @patch("core.agent.retrieve_chunks", return_value=[])
    def test_live_path_fallback_without_provider(self, retrieve):
        hits, info = live_query("question", "target")
        self.assertEqual(hits, [])
        self.assertEqual(info["usage"], [])
        self.assertIn("Could not find", info["answer"])
        self.assertEqual(retrieve.call_args.kwargs["paper_id"], "target")

    def test_cost_requires_token_usage(self):
        from evaluation.cost import estimate
        rows = [dict(usage=[dict(input_tokens=100, output_tokens=50)])]
        self.assertAlmostEqual(estimate(rows, 1, 2, .01), .0102)
        with self.assertRaises(ValueError):
            estimate([dict(usage=[None])], 1, 2, .01)
